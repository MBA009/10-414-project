"""
Gradient checks for the sparse autodiff ops (ops.py).

For each op we build a scalar loss L = sum(W * op(inputs)) with a fixed random W,
run needle's backward(), and compare every input gradient with a central finite
difference of the same loss computed in float64 dense numpy. The dense reference
is independent of our kernels, so this checks forward math and backward together.

Needs needle (skipped otherwise): put needle's python/ dir on the path with
NEEDLE_HOME=/path/to/needle/python, or copy needle's core into this repo's python/.
"""
import numpy as np
import pytest

pytest.importorskip("needle.autograd")  # needle core, not just the repo's python/needle dir
import needle as ndl
from sparse import CSRMatrix, kernels, ops

BACKENDS = kernels.available_backends()


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def random_pattern(R, C, density=0.35, seed=0):
    rng = np.random.default_rng(seed)
    A = ((rng.random((R, C)) < density) * rng.normal(size=(R, C))).astype(np.float32)
    A[0, 0] = 1.0  # at least one edge
    return A, CSRMatrix.from_dense(A)


def rand(*shape, seed=1):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def numerical_grad(f, x, eps=1e-4):
    """Central differences of the float64 scalar function f around x."""
    x = x.astype(np.float64)
    grad = np.zeros_like(x)
    for idx in np.ndindex(*x.shape):
        old = x[idx]
        x[idx] = old + eps
        hi = f(x)
        x[idx] = old - eps
        lo = f(x)
        x[idx] = old
        grad[idx] = (hi - lo) / (2 * eps)
    return grad


def check_op(needle_fn, dense_fn, inputs, out_shape, rtol=1e-3, atol=1e-3):
    """Compare needle gradients of sum(W * needle_fn(*xs)) with finite differences of dense_fn."""
    W = rand(*out_shape, seed=99)
    xs = [ndl.Tensor(x, requires_grad=True) for x in inputs]
    out = needle_fn(*xs)
    # forward matches the dense reference
    np.testing.assert_allclose(out.numpy(), dense_fn(*[x.astype(np.float64) for x in inputs]),
                               rtol=1e-4, atol=1e-4)
    ndl.summation(out * ndl.Tensor(W)).backward()
    for k, x in enumerate(inputs):
        def loss_k(xk):
            args = [a.astype(np.float64) for a in inputs]
            args[k] = xk
            return float(np.sum(W * dense_fn(*args)))
        np.testing.assert_allclose(xs[k].grad.numpy(), numerical_grad(loss_k, x),
                                   rtol=rtol, atol=atol, err_msg=f"gradient of input {k}")


def dense_with_values(A, values):
    """Dense matrix with A's sparsity pattern and the given (nnz,) values."""
    S = CSRMatrix.from_dense(A)
    out = np.zeros(A.shape, dtype=np.float64)
    out[S.row_indices(), S.col_idx] = values
    return out


def dense_edge_softmax(A, scores):
    S = CSRMatrix.from_dense(A)
    rows = S.row_indices()
    out = np.zeros_like(scores)
    for i in np.unique(rows):
        s = scores[rows == i]
        out[rows == i] = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
    return out


# ----------------------------------------------------------------------
# one test per op
# ----------------------------------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", kernels.ALGORITHMS)
def test_sparse_matmul(backend, algorithm):
    A, S = random_pattern(6, 5)
    check_op(lambda D: ops.sparse_matmul(S, D, backend=backend, algorithm=algorithm),
             lambda D: A.astype(np.float64) @ D, [rand(5, 3)], (6, 3))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", kernels.ALGORITHMS)
def test_sparse_matmul_transpose(backend, algorithm):
    A, S = random_pattern(6, 5)
    check_op(lambda G: ops.sparse_matmul_transpose(S, G, backend=backend, algorithm=algorithm),
             lambda G: A.T.astype(np.float64) @ G, [rand(6, 3)], (5, 3))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", kernels.ALGORITHMS)
def test_spmm_op_values_and_dense(backend, algorithm):
    A, S = random_pattern(6, 5)
    check_op(lambda v, D: ops.spmm_op(S, v, D, backend=backend, algorithm=algorithm),
             lambda v, D: dense_with_values(A, v) @ D,
             [rand(S.nnz, seed=4), rand(5, 3)], (6, 3))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", kernels.ALGORITHMS)
def test_spmm_transpose_op_values_and_dense(backend, algorithm):
    A, S = random_pattern(6, 5)
    check_op(lambda v, G: ops.spmm_transpose_op(S, v, G, backend=backend, algorithm=algorithm),
             lambda v, G: dense_with_values(A, v).T @ G,
             [rand(S.nnz, seed=4), rand(6, 3)], (5, 3))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", kernels.ALGORITHMS)
def test_sddmm_op(backend, algorithm):
    A, S = random_pattern(6, 5)
    rows, cols = S.row_indices(), S.col_idx
    check_op(lambda X, Y: ops.sddmm_op(S, X, Y, backend=backend, algorithm=algorithm),
             lambda X, Y: (X @ Y.T)[rows, cols],
             [rand(6, 4, seed=2), rand(5, 4, seed=3)], (S.nnz,))


def test_edge_row_sum_and_broadcast():
    A, S = random_pattern(6, 5)
    rows = S.row_indices()
    check_op(lambda v: ops.edge_row_sum(S, v),
             lambda v: np.bincount(rows, weights=v, minlength=6), [rand(S.nnz)], (6,))
    check_op(lambda x: ops.edge_row_broadcast(S, x), lambda x: x[rows], [rand(6)], (S.nnz,))


def test_edge_softmax():
    A, S = random_pattern(7, 7, density=0.5)
    check_op(lambda s: ops.edge_softmax(S, s), lambda s: dense_edge_softmax(A, s),
             [rand(S.nnz)], (S.nnz,))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", kernels.ALGORITHMS)
def test_edge_softmax_spmm_placeholder(backend, algorithm):
    A, S = random_pattern(7, 6, density=0.5)
    check_op(lambda s, H: ops.edge_softmax_spmm(S, s, H, backend=backend, algorithm=algorithm),
             lambda s, H: dense_with_values(A, dense_edge_softmax(A, s)) @ H,
             [rand(S.nnz), rand(6, 3, seed=5)], (7, 3))


# ----------------------------------------------------------------------
# composition: a GCN-style layer gives the same loss and gradients as the dense one
# ----------------------------------------------------------------------
def test_sparse_gcn_layer_matches_dense():
    A, S = random_pattern(10, 10, density=0.3)
    X, W = rand(10, 6, seed=7), rand(6, 4, seed=8)

    def loss(propagate):
        Xt, Wt = ndl.Tensor(X, requires_grad=True), ndl.Tensor(W, requires_grad=True)
        H = ndl.relu(propagate(ndl.matmul(Xt, Wt)))
        out = ndl.summation(H * H)
        out.backward()
        return out.numpy(), Xt.grad.numpy(), Wt.grad.numpy()

    sparse = loss(lambda XW: ops.sparse_matmul(S, XW))
    dense = loss(lambda XW: ndl.matmul(ndl.Tensor(A, requires_grad=False), XW))
    for s, d in zip(sparse, dense):
        np.testing.assert_allclose(s, d, rtol=1e-4, atol=1e-4)