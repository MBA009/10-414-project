# needle-sparse: sparse tensors and GNNs for needle

Extends needle (CMU 10-714) with a CSR sparse format, SpMM/SDDMM kernels, autodiff ops,
and GCN/GAT layers. Keep this repo PRIVATE (course rule).

## Status
Implemented: CSR storage (python/needle/sparse/csr.py) + tests.
Everything else is a comment-only stub describing its purpose. See docs/TASKS.md.

## Layout
    python/needle/sparse/   csr.py [done] | kernels.py ops.py layers.py datasets.py [stubs]
    src/                    sparse_backend_cpu.cc, sparse_backend_cuda.cu [stubs]
    apps/train_gcn.py       [stub]
    benchmarks/scaling.py   [stub]
    tests/                  test_csr.py [done] | test_kernels.py test_gradients.py [stubs]
    docs/                   INTERFACES.md (frozen signatures), TASKS.md

## Run the tests
    pip install numpy pytest
    pytest tests -q
