"""csr.py -- Compressed Sparse Row (CSR) matrix.   [IMPLEMENTED]

Explanation for this file:

WHY THIS FILE EXISTS
    A graph is stored as an N x N adjacency matrix, but real graphs have very
    few edges, so a dense matrix is almost all zeros and costs N^2 memory.
    CSR stores only the nonzero entries, so memory scales with the number of
    edges instead of N^2.

THE FORMAT (three flat arrays, mirroring needle's "flat buffer + metadata" idea)
    values  : the nonzero entries, listed row by row
    col_idx : the column index of each nonzero (same length as values)
    row_ptr : length R+1; row i owns entries row_ptr[i] : row_ptr[i+1]

    For eg, matrix [[0,5,0],[0,0,0],[3,0,2]]:
        values  = [5, 3, 2]
        col_idx = [1, 0, 2]
        row_ptr = [0, 1, 1, 3]   # row 1 is empty (1 to 1)

    Within a row, entries are sorted by column, with no duplicates.

THIS FILE IS PURE NUMPY (no needle dependency) so it can be tested anywhere.
Later, the three arrays can be wrapped as needle NDArrays for the GPU kernels.
"""
import numpy as np


class CSRMatrix:
    """A 2D sparse matrix in CSR layout.

    Attributes:
        values  (float32, shape (nnz,)):    nonzero entries.
        col_idx (int32,   shape (nnz,)):    column of each entry.
        row_ptr (int32,   shape (R+1,)):    start offset of each row in values/col_idx.
        shape   (tuple):                    (R, C), the logical dense shape.
    """

    def __init__(self, values, col_idx, row_ptr, shape):
        """Wrap existing CSR arrays (no copying of structure, only dtype casts)."""
        self.values = np.asarray(values, dtype=np.float32)
        self.col_idx = np.asarray(col_idx, dtype=np.int32)
        self.row_ptr = np.asarray(row_ptr, dtype=np.int32)
        self.shape = tuple(shape)
        self._transpose_struct = None
        self.device_cache = {}
        # Basic consistency checks: catches most construction bugs early.
        assert len(self.row_ptr) == self.shape[0] + 1, "row_ptr must have R+1 entries"
        assert len(self.values) == len(self.col_idx) == self.row_ptr[-1], \
            "values, col_idx and row_ptr[-1] must all equal nnz"

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @staticmethod
    def from_coo(rows, cols, vals, shape):
        """Build from coordinate (COO) lists of (row, col, value) triples.

        Entries may be in any order. Duplicate (row, col) pairs are SUMMED,
        which is convenient when building an undirected graph from edge lists.
        """
        rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
        vals = np.asarray(vals, np.float32)
        # Sort entries row-major by combining (row, col) into one integer key.
        key = rows * shape[1] + cols
        order = np.argsort(key, kind="stable")
        key, vals = key[order], vals[order]
        # Merge duplicates: sum the values that share a key.
        uniq, start = np.unique(key, return_index=True)
        vals = np.add.reduceat(vals, start) if len(vals) else vals
        r, c = uniq // shape[1], uniq % shape[1]
        # row_ptr is the cumulative count of entries per row.
        row_ptr = np.zeros(shape[0] + 1, dtype=np.int64)
        np.add.at(row_ptr, r + 1, 1)
        return CSRMatrix(vals, c, np.cumsum(row_ptr), shape)

    @staticmethod
    def from_dense(A):
        """Build from a dense 2D array, keeping only its nonzero entries."""
        A = np.asarray(A)
        r, c = np.nonzero(A)
        return CSRMatrix.from_coo(r, c, A[r, c], A.shape)

    # ------------------------------------------------------------------
    # Properties and conversion
    # ------------------------------------------------------------------
    @property
    def nnz(self):
        """Number of stored (nonzero) entries."""
        return len(self.values)

    @property
    def nbytes(self):
        """Memory used by the three CSR arrays (compare with R*C*4 for dense float32)."""
        return self.values.nbytes + self.col_idx.nbytes + self.row_ptr.nbytes

    def row_indices(self):
        """Row index of every stored entry (the 'COO view' of the sparsity pattern).

        Expands row_ptr into one row id per entry, e.g. row_ptr=[0,1,1,3] -> [0,2,2].
        Useful for kernels that loop over edges instead of rows.
        """
        return np.repeat(np.arange(self.shape[0], dtype=np.int32), np.diff(self.row_ptr))

    def to_dense(self):
        """Expand to a dense (R, C) array. Only for small matrices (tests, debugging)."""
        out = np.zeros(self.shape, dtype=np.float32)
        out[self.row_indices(), self.col_idx] = self.values
        return out

    def with_values(self, values):
        """Return a matrix with the SAME sparsity pattern but new values.

        Shares col_idx/row_ptr (no copy). Needed later for SDDMM results and
        GAT attention weights, which live on the graph's existing edges.
        """
        out = CSRMatrix(values, self.col_idx, self.row_ptr, self.shape)
        out._transpose_struct = self._transpose_struct
        return out

    def transpose(self):
        """Return the transpose as a new CSRMatrix (swap rows and columns, re-sort)."""
        return CSRMatrix.from_coo(self.col_idx, self.row_indices(), self.values,
                                  (self.shape[1], self.shape[0]))
    
    def transpose_structure(self):
        """Sparsity pattern of S^T plus the permutation that maps its entries back to S. [cached]

        Returns (t_row_ptr, t_col_idx, perm): entry e of S^T is entry perm[e] of S, so
        S^T's values are self.values[perm]. Kernels use this to compute S^T @ G as an
        ordinary row-by-row SpMM (no atomic scatter), also when the values change every
        step (GAT attention) but the pattern does not.
        """
        if self._transpose_struct is None:
            rows = self.row_indices()
            perm = np.lexsort((rows, self.col_idx)).astype(np.int32)
            t_row_ptr = np.zeros(self.shape[1] + 1, dtype=np.int32)
            np.cumsum(np.bincount(self.col_idx, minlength=self.shape[1]), out=t_row_ptr[1:])
            self._transpose_struct = (t_row_ptr, rows[perm], perm)
        return self._transpose_struct

    def transpose_with_perm(self):
        """(S^T as a CSRMatrix, perm), built from the cached transpose_structure()."""
        t_row_ptr, t_col_idx, perm = self.transpose_structure()
        T = CSRMatrix(self.values[perm], t_col_idx, t_row_ptr, (self.shape[1], self.shape[0]))
        return T, perm
