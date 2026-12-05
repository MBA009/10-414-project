"""
Tests for the sparse kernels: spmm, spmm_transpose and sddmm must match dense numpy
(A @ D, A.T @ G, (X @ Y.T)[rows, cols]) on random sparse matrices, for every backend
that is built on this machine (numpy always; C++ and CUDA after `make`) and both
algorithms (naive, load_balanced).
"""
import numpy as np
import pytest
from sparse import CSRMatrix, kernels

BACKENDS = kernels.available_backends()
ALGORITHMS = kernels.ALGORITHMS

# (rows, cols, features, density): square graph-like, rectangular, a row/column
# vector shape, an all-empty matrix, a dense-ish one, and F > 32 and not a multiple of
# 32 (the warp kernels split features into chunks of 32)
SHAPES = [(20, 20, 8, 0.2), (13, 7, 5, 0.3), (1, 9, 3, 0.5), (6, 4, 2, 0.0), (8, 8, 16, 0.9),
          (30, 25, 70, 0.4)]


def random_sparse(R, C, density, seed=0):
    rng = np.random.default_rng(seed)
    A = ((rng.random((R, C)) < density) * rng.normal(size=(R, C))).astype(np.float32)
    return A, CSRMatrix.from_dense(A)


def skewed_sparse(n=120, hub_degree=100, seed=0):
    """A few hub rows with ~hub_degree edges (> 32: several warp chunks), the rest
    with 0-2 edges: the degree skew the load-balanced kernels are built for."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        deg = hub_degree if i % 40 == 0 else rng.integers(0, 3)
        cols = rng.choice(n, size=deg, replace=False)
        A[i, cols] = rng.normal(size=deg)
    return A, CSRMatrix.from_dense(A)


def dense(shape, seed=1):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def cases():
    for R, C, F, density in SHAPES:
        yield (R, C, F, density)
    yield ("skewed", None, 40, None)


def make_case(R, C, F, density):
    if R == "skewed":
        return skewed_sparse()
    return random_sparse(R, C, density)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("R,C,F,density", list(cases()))
def test_spmm(backend, algorithm, R, C, F, density):
    A, S = make_case(R, C, F, density)
    D = dense((A.shape[1], F))
    np.testing.assert_allclose(kernels.spmm(S, D, backend=backend, algorithm=algorithm), A @ D,
                               rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("R,C,F,density", list(cases()))
def test_spmm_transpose(backend, algorithm, R, C, F, density):
    A, S = make_case(R, C, F, density)
    G = dense((A.shape[0], F))
    np.testing.assert_allclose(kernels.spmm_transpose(S, G, backend=backend, algorithm=algorithm),
                               A.T @ G, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("R,C,F,density", list(cases()))
def test_sddmm(backend, algorithm, R, C, F, density):
    A, S = make_case(R, C, F, density)
    X, Y = dense((A.shape[0], F), seed=2), dense((A.shape[1], F), seed=3)
    expected = (X @ Y.T)[S.row_indices(), S.col_idx]
    np.testing.assert_allclose(kernels.sddmm(S, X, Y, backend=backend, algorithm=algorithm),
                               expected, rtol=1e-4, atol=1e-4)


def test_edge_softmax_rows_sum_to_one():
    A, S = random_sparse(10, 10, 0.4)
    scores = dense(S.nnz) * 50  # large scores: checks the max-subtraction
    y = kernels.edge_softmax(S, scores)
    assert np.all(np.isfinite(y))
    nonempty = np.diff(S.row_ptr) > 0
    np.testing.assert_allclose(kernels.edge_row_sum(S, y)[nonempty], 1.0, rtol=1e-5)
    # matches a dense masked softmax row by row
    rows = S.row_indices()
    for i in np.flatnonzero(nonempty):
        s = scores[rows == i]
        np.testing.assert_allclose(y[rows == i], np.exp(s - s.max()) / np.exp(s - s.max()).sum(),
                                   rtol=1e-5)


def test_default_algorithm_and_bad_names():
    A, S = random_sparse(9, 9, 0.3)
    D = dense((9, 4))
    old = kernels.get_default_algorithm()
    try:
        kernels.set_default_algorithm("load_balanced")
        np.testing.assert_allclose(kernels.spmm(S, D), A @ D, rtol=1e-5, atol=1e-5)
    finally:
        kernels.set_default_algorithm(old)
    with pytest.raises(ValueError):
        kernels.spmm(S, D, algorithm="no_such_algorithm")


def test_unavailable_backend_raises():
    A, S = random_sparse(4, 4, 0.5)
    with pytest.raises(RuntimeError):
        kernels.spmm(S, dense((4, 2)), backend="tpu")


def test_transpose_structure_cache():
    A, S = random_sparse(15, 11, 0.3)
    T, perm = S.transpose_with_perm()
    np.testing.assert_array_equal(T.to_dense(), A.T)
    np.testing.assert_array_equal(T.values, S.values[perm])
    assert S.transpose_structure() is S.transpose_structure()  # computed once
    S2 = S.with_values(S.values * 3)                             # same pattern shares it
    assert S2.transpose_structure() is S.transpose_structure()