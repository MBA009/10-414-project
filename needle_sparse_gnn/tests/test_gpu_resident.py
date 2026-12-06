"""
Tests for the GPU-resident path: kernels on needle CUDA NDArrays (kernels.*_nd) and the
autodiff ops on ndl.cuda() tensors must match the numpy reference, and must keep their
results on the GPU.

Needs needle with its CUDA backend and the sparse CUDA extension (skipped otherwise).
"""
import numpy as np
import pytest

pytest.importorskip("needle.autograd")
import needle as ndl
from sparse import CSRMatrix, kernels, ops

from test_kernels import random_sparse, skewed_sparse, dense

if not (kernels.gpu_resident_available() and ndl.cuda().enabled()):
    pytest.skip("needs the CUDA sparse extension and needle's CUDA backend",
                allow_module_level=True)

ALGORITHMS = kernels.ALGORITHMS
NDArray = ndl.backend_ndarray.NDArray


def gpu(x):
    return NDArray(np.asarray(x, dtype=np.float32), device=ndl.cuda())


def graphs():
    yield random_sparse(20, 20, 0.2)
    yield random_sparse(13, 7, 0.3)
    yield random_sparse(6, 4, 0.0)  # no edges at all
    yield skewed_sparse()           # hub rows with > 32 edges


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("F", [5, 32, 70])
def test_nd_kernels_match_numpy(algorithm, F):
    for A, S in graphs():
        R, C = A.shape
        D, G = dense((C, F)), dense((R, F), seed=2)
        X, Y = dense((R, F), seed=3), dense((C, F), seed=4)
        out = kernels.spmm_nd(S, gpu(D), algorithm)
        assert out.device == ndl.cuda()
        np.testing.assert_allclose(out.numpy(), A @ D, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(kernels.spmm_transpose_nd(S, gpu(G), algorithm).numpy(),
                                   A.T @ G, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(kernels.sddmm_nd(S, gpu(X), gpu(Y), algorithm).numpy(),
                                   (X @ Y.T)[S.row_indices(), S.col_idx], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_nd_kernels_with_value_override(algorithm):
    A, S = skewed_sparse()
    v = dense(S.nnz, seed=5)
    S_v = S.with_values(v)
    D = dense((A.shape[1], 40))
    np.testing.assert_allclose(kernels.spmm_nd(S, gpu(D), algorithm, values=gpu(v)).numpy(),
                               S_v.to_dense() @ D, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(kernels.spmm_transpose_nd(S, gpu(D), algorithm, values=gpu(v)).numpy(),
                               S_v.to_dense().T @ D, rtol=1e-4, atol=1e-4)


def test_nd_edge_kernels():
    for A, S in graphs():
        scores = dense(S.nnz) * 20
        x = dense(A.shape[0], seed=6)
        np.testing.assert_allclose(kernels.edge_softmax_nd(S, gpu(scores)).numpy(),
                                   kernels.edge_softmax(S, scores), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(kernels.edge_row_sum_nd(S, gpu(scores)).numpy(),
                                   kernels.edge_row_sum(S, scores), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(kernels.edge_row_broadcast_nd(S, gpu(x)).numpy(),
                                   kernels.edge_row_broadcast(S, x))


def test_synchronize_after_async_calls():
    A, S = random_sparse(200, 200, 0.05)
    D = dense((200, 16))
    out = kernels.spmm_nd(S, gpu(D), "load_balanced")
    kernels.cuda_synchronize()  # must not raise; result is complete afterwards
    np.testing.assert_allclose(out.numpy(), A @ D, rtol=1e-4, atol=1e-4)


def test_device_csr_is_cached():
    A, S = random_sparse(30, 30, 0.2)
    assert kernels.device_csr(S) is kernels.device_csr(S)
    assert kernels.device_csr(S).nnz == S.nnz


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_ops_forward_backward_on_gpu(algorithm):
    """A small GAT-style step on ndl.cuda(): SDDMM -> EdgeSoftmax -> SpMM, then
    SparseMatMul; gradients must equal the same computation on the CPU."""
    A, S = skewed_sparse(n=80, hub_degree=50)
    Xn, Hn = dense((80, 12), seed=7), dense((80, 40), seed=8)

    def run(device):
        X = ndl.Tensor(Xn, device=device, requires_grad=True)
        H = ndl.Tensor(Hn, device=device, requires_grad=True)
        attn = ops.edge_softmax(S, ops.sddmm_op(S, X, X, algorithm=algorithm))
        out = ops.sparse_matmul(S, ops.spmm_op(S, attn, H, algorithm=algorithm),
                                algorithm=algorithm)
        loss = ndl.summation(out * out)
        loss.backward()
        return out, loss.numpy(), X.grad.numpy(), H.grad.numpy()

    out_gpu, *res_gpu = run(ndl.cuda())
    assert out_gpu.device == ndl.cuda()
    _, *res_cpu = run(ndl.cpu())
    for g, c in zip(res_gpu, res_cpu):
        np.testing.assert_allclose(g, c, rtol=1e-3, atol=1e-3)