import numpy as np
from sparse import CSRMatrix
"""
Tests for CSR, ie. see whether CSR functions created rn work
"""

# check if dense matrix to csr correctly converted
def test_example_from_docs():
    A = np.array([[0, 5, 0], [0, 0, 0], [3, 0, 2]], dtype=np.float32)
    S = CSRMatrix.from_dense(A)
    assert S.values.tolist() == [5, 3, 2]
    assert S.col_idx.tolist() == [1, 0, 2]
    assert S.row_ptr.tolist() == [0, 1, 1, 3]
    assert np.array_equal(S.to_dense(), A)

# checks if transpose and back to dense matrix work properly
def test_transpose_roundtrip():
    rng = np.random.default_rng(0)
    A = (rng.random((7, 5)) < 0.3) * rng.normal(size=(7, 5)).astype(np.float32)
    S = CSRMatrix.from_dense(A)
    assert np.allclose(S.transpose().to_dense(), A.T)
