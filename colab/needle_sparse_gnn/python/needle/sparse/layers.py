"""layers.py -- GNN layers (needle nn.Module)

PURPOSE
    High-level model building blocks that use the sparse ops.

CLASSES
    GCNLayer(in_dim, out_dim): H' = A_norm @ (H W) + b
        Multiplies H @ W first (small dense matmul), then SpMM with the normalized
        adjacency. A fixed-weight neighborhood average. ReLU is applied outside.
    DenseGCNLayer(in_dim, out_dim): H' = A_norm @ (H W) + b
        Same as GCNLayer, but uses dense matmuls instead of sparse ones 
STRETCH GOAL CLASSES (not implemented)
    GATLayer(in_dim, out_dim): learned attention weights per edge
        scores via SDDMM on existing edges -> LeakyReLU -> EdgeSoftmax -> SpMM.
        (Stretch goal.)
"""

# This file contains "substantial AI-generated code"

from typing import Any

import needle.init as init
from needle.autograd import Tensor
from needle.nn import Module, Parameter
from needle.ops.ops_mathematic import matmul

from .csr import CSRMatrix
from .ops import sparse_matmul

class GCNLayer(Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True,
                 device: Any | None = None, dtype: str = "float32") -> None:
        """
        One graph convolution (Kipf & Welling): H' = A_norm @ (H W) + b
        where A_norm = D^-1/2 (A + I) D^-1/2 comes from datasets.normalize_adjacency.

        Parameters:
        in_dim  - input feature size
        out_dim - output feature size
        bias    - add a learned bias after propagation (initialized to zero)
        Weight is Glorot/Xavier-uniform initialized, as in the GCN paper.
        The nonlinearity (ReLU) and dropout are applied outside the layer.
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.weight = Parameter(
            init.xavier_uniform(in_dim, out_dim,
                                device=device, dtype=dtype, requires_grad=True)
        )
        if bias:
            self.bias = Parameter(
                init.zeros(1, out_dim, device=device, dtype=dtype, requires_grad=True)
            )
        else:
            self.bias = None

    def forward(self, adj_norm: CSRMatrix, H: Tensor) -> Tensor:
        """adj_norm: (N, N) CSRMatrix constant, H: (N, in_dim) -> (N, out_dim)."""
        # dense (N, in) @ (in, out) first: shrinking the feature dim makes the SpMM cheaper
        out = sparse_matmul(adj_norm, H @ self.weight)
        if self.bias is not None:
            out = out + self.bias.broadcast_to(out.shape)
        return out


class DenseGCNLayer(Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = False,
                 device=None, dtype="float32"):
        """forward(adj_norm, H) = adj_norm @ (H W) + b, with adj_norm a dense Tensor."""
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = Parameter(
            init.kaiming_uniform(in_dim, out_dim, device=device, dtype=dtype,
                                 requires_grad=True))
        self.bias = None
        if bias:
            self.bias = Parameter(
                init.kaiming_uniform(out_dim, 1, device=device, dtype=dtype,
                                     requires_grad=True).reshape((1, out_dim)))

    def forward(self, adj_norm: Tensor, H: Tensor) -> Tensor:
        """adj_norm: (N, N), H: (N, in_dim) -> (N, out_dim)."""
        out = matmul(adj_norm, matmul(H, self.weight))
        if self.bias is not None:
            out = out + self.bias.broadcast_to(out.shape)
        return out
