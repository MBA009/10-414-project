"""
models.py -- full GNN models built on needle nn.Modules

    GCN(in_dim, hidden_dim, out_dim): sparse two-layer GCN of Kipf & Welling,
        Z = softmax( A_norm  ReLU( A_norm X W0 )  W1 )
        with A_norm = D^-1/2 (A + I) D^-1/2 (datasets.normalize_adjacency),
        stored as a CSRMatrix.

    DenseGCN(in_dim, hidden_dim, out_dim): the same model with A_norm as a dense
        (N, N) Tensor and ops.matmul instead of the sparse kernels. Used as a
        correctness / speed baseline for the sparse version.
"""

# This file contains "substantial AI-generated code"

import needle.nn as nn
from needle.autograd import Tensor
from needle.ops.ops_logarithmic import logsoftmax

from sparse.csr import CSRMatrix
from sparse.layers import GCNLayer, DenseGCNLayer

class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5,
                 bias: bool = False, device=None, dtype="float32"):
        """
        Parameters:
        in_dim     - input feature size (e.g. 1433 for Cora)
        hidden_dim - hidden layer size (16 in the paper)
        out_dim    - number of classes
        dropout    - dropout probability on the input of each layer (0.5 in the paper, 0 disables)
        bias       - add a bias in each GCNLayer (the paper's formula has none)

        forward() returns the logits, i.e. Z before the softmax, because needle's
        nn.SoftmaxLoss applies the softmax itself. Use predict_log_proba() for log Z.
        """
        super().__init__()
        self.gc1 = GCNLayer(in_dim, hidden_dim, bias=bias, device=device, dtype=dtype)
        self.gc2 = GCNLayer(hidden_dim, out_dim, bias=bias, device=device, dtype=dtype)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, adj_norm: CSRMatrix, X: Tensor) -> Tensor:
        """adj_norm: (N, N) CSRMatrix, X: (N, in_dim) -> logits (N, out_dim)."""
        H = self.relu(self.gc1(adj_norm, self.dropout(X)))      # ReLU(A X W0)
        return self.gc2(adj_norm, self.dropout(H))               # A H W1  (softmax comes after)

    def predict_log_proba(self, adj_norm: CSRMatrix, X: Tensor) -> Tensor:
        """log Z = logsoftmax(forward(adj_norm, X)). Dropout is active only in train() mode."""
        return logsoftmax(self.forward(adj_norm, X))


class DenseGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5,
                 bias: bool = False, device=None, dtype="float32"):
        """Same parameters as GCN, but adj_norm is a dense (N, N) Tensor."""
        super().__init__()
        self.gc1 = DenseGCNLayer(in_dim, hidden_dim, bias=bias, device=device, dtype=dtype)
        self.gc2 = DenseGCNLayer(hidden_dim, out_dim, bias=bias, device=device, dtype=dtype)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, adj_norm: Tensor, X: Tensor) -> Tensor:
        """adj_norm: (N, N) dense Tensor, X: (N, in_dim) -> logits (N, out_dim)."""
        H = self.relu(self.gc1(adj_norm, self.dropout(X)))
        return self.gc2(adj_norm, self.dropout(H))

    def predict_log_proba(self, adj_norm: Tensor, X: Tensor) -> Tensor:
        """log Z = logsoftmax(forward(adj_norm, X)). Dropout is active only in train() mode."""
        return logsoftmax(self.forward(adj_norm, X))