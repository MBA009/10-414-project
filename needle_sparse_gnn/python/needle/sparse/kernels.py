"""kernels.py -- sparse compute kernels and backend dispatch.   [IMPLEMENTED]

PURPOSE
    The single place where sparse math is dispatched to a backend:
    numpy reference -> C++ (CPU) -> CUDA (GPU). Callers (ops.py) never care which.

FUNCTIONS (signatures frozen in docs/INTERFACES.md)
    spmm(S, D)                 : S @ D, sparse (R x C) times dense (C x F) -> dense (R x F)
                                 Core GCN op: each node sums its neighbors' features.
    spmm_transpose(S, G)       : S^T @ G without building S^T. Used in the backward pass.
    sddmm(pattern, A, B)       : for every stored edge (i, j) compute dot(A[i], B[j]).
                                 Used for attention scores (GAT) and gradients w.r.t. edge values.
    Edge helpers (used by EdgeSoftmax and its gradient):
    edge_softmax(pattern, scores) : softmax over the stored entries of each row.
    edge_row_sum(pattern, values) : per-row sum of the stored entries -> (R,)
    edge_row_broadcast(pattern, x): copy x[i] onto every stored entry of row i -> (nnz,)

BACKENDS (numpy arrays in, numpy arrays out)
    "numpy" : vectorized numpy reference. Always available; the ground truth in tests.
    "cpu"   : C++ extension sparse_backend_cpu  (src/sparse_backend_cpu.cc).
    "cuda"  : CUDA extension sparse_backend_cuda (src/sparse_backend_cuda.cu). Copies the
              inputs to the GPU and the result back on every call.
    The extensions are optional: build them with `make` (see README). If one is missing
    its backend is simply not listed in available_backends().

GPU-RESIDENT PATH (needle CUDA NDArrays in, needle CUDA NDArrays out)
    spmm_nd, spmm_transpose_nd, sddmm_nd, edge_softmax_nd, edge_row_sum_nd,
    edge_row_broadcast_nd: the same operations on arrays that already live on the GPU.
    The sparse matrix is uploaded once (device_csr(S), cached on the CSRMatrix, since the
    graph does not change between epochs) and the kernels read and write needle's GPU
    buffers through their device pointers: no host<->device copies at all. The only
    per-call allocation is the output array, which needle allocates for every op anyway.
    ops.py uses this path automatically for tensors on ndl.cuda().

ALGORITHMS (algorithm=..., default set with set_default_algorithm)
    "naive"         : CPU: serial loop over rows. CUDA: one thread per row.
    "load_balanced" : CPU: OpenMP over chunks of rows holding equal numbers of edges.
                      CUDA: one warp per row for SpMM (coalesced feature reads, register
                      accumulation), one warp per edge for SDDMM.
                      Both compute S^T @ G as an SpMM over the cached transposed pattern,
                      so there is no scatter / atomicAdd.
    The numpy backend has a single implementation and accepts either name.
"""
import os

import numpy as np

from .csr import CSRMatrix

# The compiled extensions live next to this file (the build writes them here).
try:
    from . import sparse_backend_cpu as _cpu
except ImportError:
    _cpu = None
try:
    from . import sparse_backend_cuda as _cuda
except ImportError:
    _cuda = None

ALGORITHMS = ("naive", "load_balanced")


# ----------------------------------------------------------------------
# Backend and algorithm selection
# ----------------------------------------------------------------------
def available_backends():
    """Names of the backends that can run on this machine."""
    names = ["numpy"]
    if _cpu is not None:
        names.append("cpu")
    if _cuda is not None and _cuda.device_count() > 0:
        names.append("cuda")
    return names


# Default: NEEDLE_SPARSE_BACKEND if set, else the C++ kernels if built, else numpy.
# CUDA is never the default for numpy inputs because that path copies through the host.
_default_backend = os.environ.get("NEEDLE_SPARSE_BACKEND",
                                  "cpu" if _cpu is not None else "numpy")
_default_algorithm = os.environ.get("NEEDLE_SPARSE_ALGORITHM", "naive")


def set_default_backend(name):
    """Choose the backend used when a kernel is called with backend=None."""
    global _default_backend
    _check_backend(name)
    _default_backend = name


def get_default_backend():
    return _default_backend


def set_default_algorithm(name):
    """Choose the algorithm used when a kernel or op is called with algorithm=None."""
    global _default_algorithm
    _check_algorithm(name)
    _default_algorithm = name


def get_default_algorithm():
    return _default_algorithm


def _check_backend(name):
    if name not in available_backends():
        raise RuntimeError(f"sparse backend {name!r} is not available "
                           f"(available: {available_backends()}); did you build it with `make`?")


def _check_algorithm(name):
    if name not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {name!r}, expected one of {ALGORITHMS}")


def _resolve(backend, algorithm):
    """Fill in defaults and validate; returns (backend, balanced: bool)."""
    backend = backend or _default_backend
    algorithm = algorithm or _default_algorithm
    _check_backend(backend)
    _check_algorithm(algorithm)
    return backend, algorithm == "load_balanced"


def _f32(x):
    """Contiguous float32 view/copy, the layout every backend expects."""
    return np.ascontiguousarray(x, dtype=np.float32)


# ----------------------------------------------------------------------
# numpy reference kernels
#   All three work edge-by-edge on the "COO view" of the pattern:
#   edge e connects row rows[e] to column col_idx[e] with weight values[e].
# ----------------------------------------------------------------------
def _spmm_numpy(S, D):
    out = np.zeros((S.shape[0], D.shape[1]), dtype=np.float32)
    # every edge (i, j, v) adds v * D[j] into out[i]; add.at handles repeated rows
    np.add.at(out, S.row_indices(), S.values[:, None] * D[S.col_idx])
    return out


def _spmm_transpose_numpy(S, G):
    out = np.zeros((S.shape[1], G.shape[1]), dtype=np.float32)
    # same edges, roles swapped: edge (i, j, v) adds v * G[i] into out[j]
    np.add.at(out, S.col_idx, S.values[:, None] * G[S.row_indices()])
    return out


def _sddmm_numpy(pattern, A, B):
    # row-wise dot product of the gathered endpoint features
    return np.einsum("ef,ef->e", A[pattern.row_indices()], B[pattern.col_idx]).astype(np.float32)


# ----------------------------------------------------------------------
# Public kernels (numpy arrays)
# ----------------------------------------------------------------------
def spmm(S: CSRMatrix, D, backend=None, algorithm=None):
    """S @ D for sparse S (R x C) and dense D (C x F) -> dense (R x F)."""
    D = _f32(D)
    assert D.ndim == 2 and D.shape[0] == S.shape[1], f"spmm: {S.shape} @ {D.shape}"
    backend, balanced = _resolve(backend, algorithm)
    if backend == "numpy":
        return _spmm_numpy(S, D)
    ext = _cpu if backend == "cpu" else _cuda
    return ext.spmm(S.row_ptr, S.col_idx, S.values, D, balanced)


def spmm_transpose(S: CSRMatrix, G, backend=None, algorithm=None):
    """S^T @ G for sparse S (R x C) and dense G (R x F) -> dense (C x F), without forming S^T."""
    G = _f32(G)
    assert G.ndim == 2 and G.shape[0] == S.shape[0], f"spmm_transpose: {S.shape}^T @ {G.shape}"
    backend, balanced = _resolve(backend, algorithm)
    if backend == "numpy":
        return _spmm_transpose_numpy(S, G)
    ext = _cpu if backend == "cpu" else _cuda
    if balanced:
        # row-parallel SpMM over the cached transposed pattern: no scatter, no atomics
        T, _ = S.transpose_with_perm()
        return ext.spmm(T.row_ptr, T.col_idx, T.values, G, True)
    return ext.spmm_transpose(S.row_ptr, S.col_idx, S.values, G, S.shape[1])


def sddmm(pattern: CSRMatrix, A, B, backend=None, algorithm=None):
    """values[e] = dot(A[row(e)], B[col(e)]) for every stored entry e of pattern -> (nnz,).

    Only the sparsity pattern is used; pattern.values are ignored.
    A is (R x F), B is (C x F).
    """
    A, B = _f32(A), _f32(B)
    assert A.ndim == B.ndim == 2 and A.shape[1] == B.shape[1], f"sddmm: {A.shape}, {B.shape}"
    assert A.shape[0] == pattern.shape[0] and B.shape[0] == pattern.shape[1], \
        f"sddmm: pattern {pattern.shape} vs A {A.shape}, B {B.shape}"
    backend, balanced = _resolve(backend, algorithm)
    if backend == "numpy":
        return _sddmm_numpy(pattern, A, B)
    ext = _cpu if backend == "cpu" else _cuda
    return ext.sddmm(pattern.row_ptr, pattern.col_idx, A, B, balanced)


# ----------------------------------------------------------------------
# Edge helpers (numpy; cheap O(nnz) passes)
# ----------------------------------------------------------------------
def edge_row_sum(pattern: CSRMatrix, values):
    """out[i] = sum of values[e] over the stored entries e of row i -> (R,)."""
    out = np.zeros(pattern.shape[0], dtype=np.float32)
    np.add.at(out, pattern.row_indices(), _f32(values))
    return out


def edge_row_broadcast(pattern: CSRMatrix, x):
    """values[e] = x[row(e)]: copy a per-row quantity onto each of the row's entries -> (nnz,)."""
    return _f32(x).reshape(-1)[pattern.row_indices()]


def edge_softmax(pattern: CSRMatrix, scores):
    """Softmax of scores over the stored entries of each row -> (nnz,).

    Each row's weights sum to 1 (empty rows produce nothing). The per-row max is
    subtracted first so large scores do not overflow exp.
    """
    scores = _f32(scores)
    rows = pattern.row_indices()
    row_max = np.full(pattern.shape[0], -np.inf, dtype=np.float32)
    np.maximum.at(row_max, rows, scores)
    e = np.exp(scores - row_max[rows])
    return e / edge_row_sum(pattern, e)[rows]


# ----------------------------------------------------------------------
# GPU-resident path: needle CUDA NDArrays, no host <-> device copies
# ----------------------------------------------------------------------
def gpu_resident_available():
    """True when the CUDA extension is built and a GPU is visible."""
    return "cuda" in available_backends()


def cuda_synchronize():
    """Wait until all queued GPU kernels have finished (the *_nd calls return before the
    GPU is done, like needle's own CUDA ops). Use it to time GPU work correctly."""
    if gpu_resident_available():
        _cuda.synchronize()


def is_cuda_ndarray(x):
    """True for a needle NDArray stored on the GPU (numpy arrays and CPU NDArrays are not)."""
    return getattr(getattr(x, "device", None), "name", None) == "cuda" and hasattr(x, "_handle")


def device_csr(S: CSRMatrix):
    """The GPU copy of S (pattern, values, row indices and transposed pattern). [cached]

    Built on first use and kept on S.device_cache, so a fixed graph is uploaded once and
    reused by every epoch. Treat S as immutable afterwards (use S.with_values() for new
    values: that returns a new CSRMatrix with its own cache).
    """
    if "cuda" not in S.device_cache:
        if not gpu_resident_available():
            raise RuntimeError("the CUDA sparse backend is not built or no GPU is visible")
        t_row_ptr, t_col_idx, perm = S.transpose_structure()
        S.device_cache["cuda"] = _cuda.DeviceCSR(S.row_ptr, S.col_idx, S.values, t_row_ptr,
                                                 t_col_idx, perm, S.shape[1])
    return S.device_cache["cuda"]


def _ptr(a):
    """Device address of a compact float32 needle CUDA NDArray (offset counts elements)."""
    assert a.is_compact(), "GPU kernels need compact arrays"
    return a._handle.ptr() + a._offset * 4


def _empty_like_device(shape, like):
    """Uninitialized needle NDArray on like's device (every kernel writes all of its output)."""
    return type(like).make(tuple(shape), device=like.device)


def _balanced(algorithm):
    algorithm = algorithm or _default_algorithm
    _check_algorithm(algorithm)
    return algorithm == "load_balanced"


def spmm_nd(S: CSRMatrix, D, algorithm=None, values=None):
    """S @ D on the GPU. D: (C x F) CUDA NDArray. values: optional (nnz,) CUDA NDArray
    that replaces S.values (learnable edge weights, e.g. GAT attention)."""
    D = D.compact()
    assert len(D.shape) == 2 and D.shape[0] == S.shape[1], f"spmm: {S.shape} @ {D.shape}"
    out = _empty_like_device((S.shape[0], D.shape[1]), D)
    vptr = _ptr(values.compact()) if values is not None else 0
    _cuda.spmm_device(device_csr(S), _ptr(D), _ptr(out), D.shape[1], _balanced(algorithm), vptr)
    return out


def spmm_transpose_nd(S: CSRMatrix, G, algorithm=None, values=None):
    """S^T @ G on the GPU. G: (R x F) CUDA NDArray. values: as in spmm_nd."""
    G = G.compact()
    assert len(G.shape) == 2 and G.shape[0] == S.shape[0], f"spmm_transpose: {S.shape}^T @ {G.shape}"
    out = _empty_like_device((S.shape[1], G.shape[1]), G)
    vptr = _ptr(values.compact()) if values is not None else 0
    _cuda.spmm_transpose_device(device_csr(S), _ptr(G), _ptr(out), G.shape[1],
                                _balanced(algorithm), vptr)
    return out


def sddmm_nd(pattern: CSRMatrix, A, B, algorithm=None):
    """dot(A[row e], B[col e]) for every stored entry e, on the GPU -> (nnz,) CUDA NDArray."""
    A, B = A.compact(), B.compact()
    assert len(A.shape) == len(B.shape) == 2 and A.shape[1] == B.shape[1], f"sddmm: {A.shape}, {B.shape}"
    assert A.shape[0] == pattern.shape[0] and B.shape[0] == pattern.shape[1], \
        f"sddmm: pattern {pattern.shape} vs A {A.shape}, B {B.shape}"
    out = _empty_like_device((pattern.nnz,), A)
    _cuda.sddmm_device(device_csr(pattern), _ptr(A), _ptr(B), _ptr(out), A.shape[1],
                       _balanced(algorithm))
    return out


def edge_softmax_nd(pattern: CSRMatrix, scores):
    """edge_softmax on the GPU (one warp per row): (nnz,) CUDA NDArray -> (nnz,)."""
    scores = scores.compact()
    out = _empty_like_device((pattern.nnz,), scores)
    _cuda.edge_softmax_device(device_csr(pattern), _ptr(scores), _ptr(out))
    return out


def edge_row_sum_nd(pattern: CSRMatrix, values):
    """edge_row_sum on the GPU: (nnz,) CUDA NDArray -> (R,)."""
    values = values.compact()
    out = _empty_like_device((pattern.shape[0],), values)
    _cuda.edge_row_sum_device(device_csr(pattern), _ptr(values), _ptr(out))
    return out


def edge_row_broadcast_nd(pattern: CSRMatrix, x):
    """edge_row_broadcast on the GPU: (R,) CUDA NDArray -> (nnz,)."""
    x = x.compact()
    out = _empty_like_device((pattern.nnz,), x)
    _cuda.edge_row_broadcast_device(device_csr(pattern), _ptr(x), _ptr(out))
    return out