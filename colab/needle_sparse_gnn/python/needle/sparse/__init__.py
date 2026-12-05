"""Sparse tensor subsystem for needle.

STATUS: CSR storage (csr.py), naive SpMM / SpMM^T / SDDMM kernels for numpy, C++ and
CUDA (kernels.py, src/), and the autodiff ops (ops.py) are implemented. Layers and
datasets are implemented.

ops.py needs needle's autograd; it is only loaded when needle can be imported, so the
CSR format and the kernels stay usable (and testable) on their own.
"""
from .csr import CSRMatrix
from . import kernels

try:
    from . import ops
except ImportError:  # needle not importable: CSR and kernels still work
    ops = None