"""ops.py -- autodiff operators for needle.   [IMPLEMENTED]

PURPOSE
    Wrap the kernels as needle TensorOps with compute() and gradient() so sparse
    layers can be trained with loss.backward().

DESIGN
    needle Tensors hold NDArrays, not CSR objects, so the CSRMatrix is passed to the
    op's constructor as a constant (like PowerScalar stores its scalar). When edge
    values must be learned (GAT attention), they travel as a separate dense (nnz,)
    Tensor on that fixed pattern, so autodiff sees them as an ordinary input.

    Every gradient is written with these same ops, never with raw kernels, so the
    backward graph is itself differentiable. The ops close under differentiation:
        SpMM   <->  SDDMM          (the gradient of each is built from the other)
        EdgeRowSum <-> EdgeRowBroadcast

OPS
    SparseMatMul(S)(D)          : Y = S @ D, S constant.       dD = S^T @ g
    SparseMatMulTranspose(S)(G) : Y = S^T @ G, S constant.     dG = S @ g
    SpMMOp(p)(values, D)        : Y = S(values) @ D.           dvalues = sddmm(p, g, D), dD = S^T @ g
    SpMMTransposeOp(p)(v, G)    : Y = S(v)^T @ G.              dv = sddmm(p, G, g),     dG = S @ g
    SDDMMOp(p)(A, B)            : y[e] = <A[row e], B[col e]>. dA = S(g) @ B, dB = S(g)^T @ A
    EdgeRowSum(p)(values)       : per-row sum -> (R,).         d = broadcast g to edges
    EdgeRowBroadcast(p)(x)      : x[row e] -> (nnz,).          d = per-row sum of g
    EdgeSoftmax(p)(scores)      : softmax over each row's edges.
                                  d = y * (g - rowsum(y * g)[row])

PLACEHOLDER (correct today, built from the existing pieces; to be replaced)
    EdgeSoftmaxSpMM(p)(scores, H): edge_softmax then SpMM, i.e. GAT neighbour aggregation.
        Planned: one fused kernel (FusedMM style) that never stores the (nnz,)
        attention weights and recomputes them in the backward pass.

BACKEND CHOICE
    Tensors on ndl.cuda() (with the CUDA extension built, backend None or "cuda") run on
    the GPU-resident path: the graph is uploaded once and cached, and the kernels work
    directly on needle's GPU buffers, forward and backward, with no host copies.
    Anything else goes through numpy: inputs are copied to the host, run on `backend`
    (None = kernels' default), and copied back into an array on the input's device.
    algorithm=None uses kernels.get_default_algorithm(); "load_balanced" selects the
    OpenMP / warp-per-row kernels.

TESTING
    tests/test_gradients.py compares every op against dense algebra and
    finite-difference gradients.
"""
import numpy as np

try:  # imported as needle.sparse (the sparse package sits inside needle)
    from ..autograd import TensorOp
except ImportError:  # imported as a top-level "sparse" package with needle on sys.path
    from needle.autograd import TensorOp

from . import kernels
from .csr import CSRMatrix


# ----------------------------------------------------------------------
# NDArray <-> numpy plumbing shared by every op
# ----------------------------------------------------------------------
def _to_numpy(x):
    """compute() receives NDArrays (needle backend) or numpy arrays (numpy backend)."""
    return x if isinstance(x, np.ndarray) else x.numpy()


def _like(out, ref):
    """Wrap a numpy result back into the array type and device of the input ref."""
    if isinstance(ref, np.ndarray):
        return out
    return type(ref)(out, device=ref.device)


class _SparseOp(TensorOp):
    """Base class: stores the constant sparse pattern and the kernel options."""

    def __init__(self, pattern: CSRMatrix, backend=None, algorithm=None):
        self.pattern = pattern
        self.backend = backend
        self.algorithm = algorithm

    def _on_gpu(self, ref):
        """Use the GPU-resident kernels: input already on the GPU, CUDA path allowed."""
        return (self.backend in (None, "cuda") and kernels.is_cuda_ndarray(ref)
                and kernels.gpu_resident_available())

    def _kw(self, ref):
        """Options for the numpy-array kernels. A CUDA input that cannot stay on the GPU
        (backend forced to "cpu"/"numpy") is computed on the host and copied back."""
        backend = self.backend
        if backend is None and kernels.is_cuda_ndarray(ref) and "cuda" in kernels.available_backends():
            backend = "cuda"
        return dict(backend=backend, algorithm=self.algorithm)

    def _same(self, op_cls):
        """Build another sparse op on the same pattern with the same kernel options."""
        return op_cls(self.pattern, backend=self.backend, algorithm=self.algorithm)


# ----------------------------------------------------------------------
# SpMM with a constant sparse matrix (GCN propagation)
# ----------------------------------------------------------------------
class SparseMatMul(_SparseOp):
    """Y = S @ D for a constant sparse S (R x C) and a dense Tensor D (C x F)."""

    def compute(self, D):
        if self._on_gpu(D):
            return kernels.spmm_nd(self.pattern, D, self.algorithm)
        return _like(kernels.spmm(self.pattern, _to_numpy(D), **self._kw(D)), D)

    def gradient(self, out_grad, node):
        # Y = S D  =>  dL/dD = S^T dL/dY. S is constant, so this is the only gradient.
        return self._same(SparseMatMulTranspose)(out_grad)


class SparseMatMulTranspose(_SparseOp):
    """Y = S^T @ G for a constant sparse S (R x C) and a dense Tensor G (R x F)."""

    def compute(self, G):
        if self._on_gpu(G):
            return kernels.spmm_transpose_nd(self.pattern, G, self.algorithm)
        return _like(kernels.spmm_transpose(self.pattern, _to_numpy(G), **self._kw(G)), G)

    def gradient(self, out_grad, node):
        return self._same(SparseMatMul)(out_grad)


def sparse_matmul(S, D, backend=None, algorithm=None):
    return SparseMatMul(S, backend, algorithm)(D)


def sparse_matmul_transpose(S, G, backend=None, algorithm=None):
    return SparseMatMulTranspose(S, backend, algorithm)(G)


# ----------------------------------------------------------------------
# SpMM with learnable edge values (GAT aggregation)
# ----------------------------------------------------------------------
class SpMMOp(_SparseOp):
    """Y = S @ D where S has the fixed pattern and its (nnz,) values are a Tensor input."""

    def compute(self, values, D):
        if self._on_gpu(D):
            return kernels.spmm_nd(self.pattern, D, self.algorithm, values=values)
        S = self.pattern.with_values(_to_numpy(values))
        return _like(kernels.spmm(S, _to_numpy(D), **self._kw(D)), D)

    def gradient(self, out_grad, node):
        values, D = node.inputs
        # Y[i] = sum_e v_e D[col e]  =>  dv_e = <g[row e], D[col e]>,  dD = S^T g
        grad_values = self._same(SDDMMOp)(out_grad, D)
        grad_D = self._same(SpMMTransposeOp)(values, out_grad)
        return grad_values, grad_D


class SpMMTransposeOp(_SparseOp):
    """Y = S^T @ G where S has the fixed pattern and its (nnz,) values are a Tensor input."""

    def compute(self, values, G):
        if self._on_gpu(G):
            return kernels.spmm_transpose_nd(self.pattern, G, self.algorithm, values=values)
        S = self.pattern.with_values(_to_numpy(values))
        return _like(kernels.spmm_transpose(S, _to_numpy(G), **self._kw(G)), G)

    def gradient(self, out_grad, node):
        values, G = node.inputs
        # Y[j] = sum_{e: col e = j} v_e G[row e]  =>  dv_e = <G[row e], g[col e]>,  dG = S g
        grad_values = self._same(SDDMMOp)(G, out_grad)
        grad_G = self._same(SpMMOp)(values, out_grad)
        return grad_values, grad_G


def spmm_op(pattern, values, D, backend=None, algorithm=None):
    return SpMMOp(pattern, backend, algorithm)(values, D)


def spmm_transpose_op(pattern, values, G, backend=None, algorithm=None):
    return SpMMTransposeOp(pattern, backend, algorithm)(values, G)


# ----------------------------------------------------------------------
# SDDMM (attention scores on existing edges)
# ----------------------------------------------------------------------
class SDDMMOp(_SparseOp):
    """y[e] = <A[row e], B[col e]> for every stored entry e of the pattern -> (nnz,)."""

    def compute(self, A, B):
        if self._on_gpu(A):
            return kernels.sddmm_nd(self.pattern, A, B, self.algorithm)
        return _like(kernels.sddmm(self.pattern, _to_numpy(A), _to_numpy(B), **self._kw(A)), A)

    def gradient(self, out_grad, node):
        A, B = node.inputs
        # Let S_g be the pattern carrying out_grad as values:
        #   dA[i] = sum_{e in row i} g_e B[col e] = (S_g B)[i]
        #   dB[j] = sum_{e: col e = j} g_e A[row e] = (S_g^T A)[j]
        grad_A = self._same(SpMMOp)(out_grad, B)
        grad_B = self._same(SpMMTransposeOp)(out_grad, A)
        return grad_A, grad_B


def sddmm_op(pattern, A, B, backend=None, algorithm=None):
    return SDDMMOp(pattern, backend, algorithm)(A, B)


# ----------------------------------------------------------------------
# Per-row reductions over edges (used by EdgeSoftmax's gradient)
# ----------------------------------------------------------------------
class EdgeRowSum(_SparseOp):
    """out[i] = sum of the (nnz,) values stored in row i -> (R,)."""

    def compute(self, values):
        if self._on_gpu(values):
            return kernels.edge_row_sum_nd(self.pattern, values)
        return _like(kernels.edge_row_sum(self.pattern, _to_numpy(values)), values)

    def gradient(self, out_grad, node):
        return self._same(EdgeRowBroadcast)(out_grad)


class EdgeRowBroadcast(_SparseOp):
    """values[e] = x[row e] for a per-row Tensor x (R,) -> (nnz,)."""

    def compute(self, x):
        if self._on_gpu(x):
            return kernels.edge_row_broadcast_nd(self.pattern, x)
        return _like(kernels.edge_row_broadcast(self.pattern, _to_numpy(x)), x)

    def gradient(self, out_grad, node):
        return self._same(EdgeRowSum)(out_grad)


def edge_row_sum(pattern, values):
    return EdgeRowSum(pattern)(values)


def edge_row_broadcast(pattern, x):
    return EdgeRowBroadcast(pattern)(x)


# ----------------------------------------------------------------------
# EdgeSoftmax (GAT attention normalization)
# ----------------------------------------------------------------------
def _edge_softmax_backward(op, y, g):
    """dL/dscores for y = edge_softmax(scores): y * (g - rowsum(y * g)[row]).

    Same formula as the dense softmax gradient, applied independently to each row's edges.
    """
    row_dot = op._same(EdgeRowSum)(y * g)
    return y * (g - op._same(EdgeRowBroadcast)(row_dot))


class EdgeSoftmax(_SparseOp):
    """Softmax of (nnz,) edge scores over the stored entries of each row -> (nnz,)."""

    def compute(self, scores):
        if self._on_gpu(scores):
            return kernels.edge_softmax_nd(self.pattern, scores)
        return _like(kernels.edge_softmax(self.pattern, _to_numpy(scores)), scores)

    def gradient(self, out_grad, node):
        # node is the softmax output y, so the forward result is reused, not recomputed
        return _edge_softmax_backward(self, node, out_grad)


def edge_softmax(pattern, scores):
    return EdgeSoftmax(pattern)(scores)


# ----------------------------------------------------------------------
# PLACEHOLDER: fused attention aggregation
# ----------------------------------------------------------------------
class EdgeSoftmaxSpMM(_SparseOp):
    """Y = S(edge_softmax(scores)) @ H: normalize edge scores per row, then aggregate H.

    PLACEHOLDER: computes the same thing as spmm_op(p, edge_softmax(p, scores), H)
    with the unfused kernels and an intermediate (nnz,) attention array. The planned
    version is a single fused kernel that keeps the attention weights in registers
    and recomputes them in the backward pass; this op fixes its interface so GATLayer
    can switch to it without changes.
    """

    def compute(self, scores, H):
        if self._on_gpu(H):
            attn = kernels.edge_softmax_nd(self.pattern, scores)
            return kernels.spmm_nd(self.pattern, H, self.algorithm, values=attn)
        kw = self._kw(H)
        attn = kernels.edge_softmax(self.pattern, _to_numpy(scores))
        out = kernels.spmm(self.pattern.with_values(attn), _to_numpy(H), **kw)
        return _like(out, H)

    def gradient(self, out_grad, node):
        scores, H = node.inputs
        # Recompute the attention weights as a Tensor (instead of storing them in forward).
        attn = self._same(EdgeSoftmax)(scores)
        grad_attn = self._same(SDDMMOp)(out_grad, H)
        grad_H = self._same(SpMMTransposeOp)(attn, out_grad)
        return _edge_softmax_backward(self, attn, grad_attn), grad_H


def edge_softmax_spmm(pattern, scores, H, backend=None, algorithm=None):
    return EdgeSoftmaxSpMM(pattern, backend, algorithm)(scores, H)
