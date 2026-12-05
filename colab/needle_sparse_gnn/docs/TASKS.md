# Status and task split

## Implemented
- CSRMatrix (python/needle/sparse/csr.py): from_dense, from_coo, to_dense, transpose,
  with_values, nnz, nbytes. Tested in tests/test_csr.py.

## Not implemented (each file holds a comment describing its plan)
kernels.py, ops.py, layers.py, datasets.py, src/*.cc|cu, apps/train_gcn.py,
benchmarks/scaling.py, tests/test_kernels.py, tests/test_gradients.py

## Bilal: Initial scaffoling, CSR implementation
## Kerem: SpMM, SpMM^T, SDDMM*, autodiff and layers (ops.py, layers.py)    SparseMatMul gradient, SDDMM, EdgeSoftmax, GCN, GAT
## Chloe: data, training, experiments, video (datasets.py, apps/, benchmarks/)    dense baseline first

## Milestones
Nov 28 video, Dec 7 report + code (50% prose, 50% code; layout and comments graded).
Core: CSR + SpMM + SparseMatMul autodiff + GCN + scaling plot. Stretch: SDDMM/GAT, load-balanced kernel.


Note: I can also help out with the SpMM stuff (bilal)
