"""datasets.py -- graph data loading and preprocessing.

    normalize_adjacency(A)    : D^-1/2 (A + I) D^-1/2, the GCN renormalization trick
                                (adds self-loops, scales each edge by endpoint degrees).
    GraphDataset              : base class for full-batch node-classification graphs. Exposes
                                .adj (CSRMatrix), .X, .y, .train_mask / .val_mask / .test_mask,
                                .n_classes and .adj_dense().
    CoraDataset()             : Cora from the raw LINQS files in <repo>/data/cora
                                (cora.content / cora.cites).
    SyntheticGraphDataset(n)  : random graph with planted classes, for tests and scaling studies
                                (lets us grow N to show where dense adjacency runs out of memory).
    ArxivDataset()            : ogbn-arxiv via the `ogb` package, from <repo>/data/ogbn_arxiv
                            (fixed time-based split; dense adjacency would be ~115 GB).

Construct the dataset you want directly, e.g. CoraDataset() or
SyntheticGraphDataset(20000, avg_degree=8)
"""

# This file contains "substantial AI-generated code"

from pathlib import Path
from typing import List, Optional

import numpy as np

from .csr import CSRMatrix

try:
    from ..data.data_basic import Dataset
except ImportError:                      # package imported as top-level `sparse`
    from needle.data.data_basic import Dataset

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
ARXIV_DIR = DATA_DIR / "ogbn_arxiv"
ARXIV_FILES = ("raw/edge", "raw/node-feat", "raw/node-label",
               "split/time/train", "split/time/valid", "split/time/test")
CORA_DIR = DATA_DIR / "cora"

# --------------------------------------------------------------------------
# Adjacency normalization
# --------------------------------------------------------------------------
def _normalize_edges(rows, cols, n, symmetrize=True):
    """Edge arrays -> CSRMatrix of D^-1/2 (A + I) D^-1/2.

    Weights are binarized (duplicate edges and existing self-loops are collapsed),
    then self-loops are added and each edge (i, j) is scaled by 1/sqrt(d_i d_j),
    where d includes the self-loop (so d >= 1 and isolated nodes are safe).
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    loops = np.arange(n, dtype=np.int64)
    if symmetrize:
        r = np.concatenate([rows, cols, loops])
        c = np.concatenate([cols, rows, loops])
    else:
        r = np.concatenate([rows, loops])
        c = np.concatenate([cols, loops])

    key = np.unique(r * n + c)          # sorted by (row, col), deduplicated
    r, c = key // n, key % n

    deg = np.bincount(r, minlength=n).astype(np.float32)
    d_inv_sqrt = deg ** -0.5
    vals = (d_inv_sqrt[r] * d_inv_sqrt[c]).astype(np.float32)

    return CSRMatrix.from_coo(r.astype(np.int32), c.astype(np.int32), vals, (n, n))


def normalize_adjacency(A, symmetrize=True):
    """D^-1/2 (A + I) D^-1/2 for a CSRMatrix A (square). Stored values of A are ignored."""
    n_rows, n_cols = A.shape
    assert n_rows == n_cols, "adjacency must be square"
    row_ptr = np.asarray(A.row_ptr, dtype=np.int64)
    rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(row_ptr))
    cols = np.asarray(A.col_idx, dtype=np.int64)
    return _normalize_edges(rows, cols, n_rows, symmetrize=symmetrize)


# --------------------------------------------------------------------------
# Splits / helpers
# --------------------------------------------------------------------------
def _masks_from_indices(n, train_idx, val_idx, test_idx):
    masks = []
    for idx in (train_idx, val_idx, test_idx):
        m = np.zeros(n, dtype=bool)
        m[np.asarray(idx, dtype=np.int64)] = True
        masks.append(m)
    return tuple(masks)


def _per_class_split(y, n_classes, per_class, n_val, n_test, seed):
    """Planetoid-style split: `per_class` train nodes per class, then n_val / n_test from the rest."""
    rng = np.random.RandomState(seed)
    train = []
    for c in range(n_classes):
        idx = np.flatnonzero(y == c)
        train.append(rng.choice(idx, size=min(per_class, len(idx)), replace=False))
    train = np.concatenate(train)
    rest = np.setdiff1d(np.arange(len(y)), train)
    rest = rng.permutation(rest)
    return train, rest[:n_val], rest[n_val:n_val + n_test]


# --------------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------------
class GraphDataset(Dataset):
    """Base for full-batch node-classification graphs.

    Subclasses must set:
        adj        - CSRMatrix, D^-1/2 (A + I) D^-1/2, shape (N, N)
        X          - float32 (N, F)
        y          - int64 (N,)
        train_mask, val_mask, test_mask - bool (N,)
    """

    @property
    def n_classes(self) -> int:
        return int(self.y.max()) + 1

    def adj_dense(self, max_gb: float = 15.0) -> np.ndarray:
        """Dense float32 (N, N) copy of adj. Refuses if it would exceed max_gb."""
        n = self.adj.shape[0]
        gb = n * n * 4 / 2**30
        if gb > max_gb:
            raise MemoryError(f"dense adjacency would need {gb:.1f} GB (N={n}); "
                            f"pass a larger max_gb to override")
        return self.adj.to_dense().astype(np.float32)

    def __getitem__(self, index) -> object:
        """
        Returns (features, label) for the node(s) at index.
        An int gives X of shape (F,) and a scalar label; a slice or index array gives (k, F) and (k,).
        The graph itself lives in .adj.
        """
        X, y = self.X[index], self.y[index]
        if self.transforms:
            X = self.apply_transforms(X)
        return X, y

    def __len__(self) -> int:
        """Number of nodes."""
        return self.X.shape[0]


# --------------------------------------------------------------------------
# Cora
# --------------------------------------------------------------------------
class CoraDataset(GraphDataset):
    def __init__(
        self,
        seed: int = 0,
        train_per_class: int = 20,
        n_val: int = 500,
        n_test: int = 1000,
        transforms: Optional[List] = None,
    ):
        """
        Reads the raw LINQS files data/cora/cora.content and cora.cites.

        Parameters:
        seed - seeds the random train/val/test split (graph, features, labels don't depend on it)
        train_per_class, n_val, n_test - split sizes (Cora has no official split in the raw files)
        transforms - applied to a node's feature vector in __getitem__
        Attributes:
        adj        - CSRMatrix, D^-1/2 (A + I) D^-1/2, shape (N, N)
        X          - float32 (N, F) binary bag-of-words features
        y          - int64 (N,) class ids (classes sorted by name)
        classes    - list of class names, index = class id
        train_mask, val_mask, test_mask - bool (N,)
        """
        super().__init__(transforms)

        # <paper_id> <word attributes>+ <class_label>
        ids, feats, labels = [], [], []
        with open(CORA_DIR / "cora.content") as f:
            for line in f:
                p = line.split()
                if p:
                    ids.append(p[0])
                    feats.append(np.asarray(p[1:-1], dtype=np.float32))
                    labels.append(p[-1])
        self.X = np.stack(feats)
        self.classes = sorted(set(labels))
        cls_to_int = {c: i for i, c in enumerate(self.classes)}
        self.y = np.asarray([cls_to_int[c] for c in labels], dtype=np.int64)
        id_to_idx = {p: i for i, p in enumerate(ids)}

        # <cited id> <citing id>; direction is irrelevant (adjacency is symmetrized)
        src, dst = [], []
        with open(CORA_DIR / "cora.cites") as f:
            for line in f:
                p = line.split()
                if len(p) == 2 and p[0] in id_to_idx and p[1] in id_to_idx:
                    src.append(id_to_idx[p[0]])
                    dst.append(id_to_idx[p[1]])
        n = len(ids)
        self.adj = _normalize_edges(src, dst, n)

        tr, va, te = _per_class_split(self.y, len(self.classes), train_per_class, n_val, n_test, seed)
        self.train_mask, self.val_mask, self.test_mask = _masks_from_indices(n, tr, va, te)


# --------------------------------------------------------------------------
# Synthetic graph
# --------------------------------------------------------------------------
class SyntheticGraphDataset(GraphDataset):
    def __init__(
        self,
        n: int,
        avg_degree: int = 8,
        n_features: int = 64,
        n_classes: int = 7,
        seed: int = 0,
        p_in: float = 0.8,
        feature_noise: float = 1.0,
        train_frac: float = 0.6,
        val_frac: float = 0.2,
        transforms: Optional[List] = None,
    ):
        """Planted-partition graph, O(E) memory.

        About n * avg_degree / 2 undirected edges; each edge's second endpoint is drawn from the
        source's class with probability p_in, otherwise uniformly. Features are class centroid +
        Gaussian noise, so a GCN can beat an MLP when p_in is high.
        Same attributes as CoraDataset (adj, X, y, classes, masks).
        """
        super().__init__(transforms)
        rng = np.random.RandomState(seed)
        y = rng.randint(0, n_classes, size=n).astype(np.int64)

        m = int(n * avg_degree // 2)
        src = rng.randint(0, n, size=m)
        in_class = rng.rand(m) < p_in

        # class-conditional sampling without building per-class lists in a loop
        order = np.argsort(y, kind="stable")
        counts = np.bincount(y, minlength=n_classes)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        cs = y[src]
        offs = (rng.rand(m) * counts[cs]).astype(np.int64)
        dst_in = order[starts[cs] + offs]
        dst = np.where(in_class, dst_in, rng.randint(0, n, size=m))

        self.adj = _normalize_edges(src, dst, n)

        centroids = rng.randn(n_classes, n_features).astype(np.float32)
        self.X = centroids[y] + feature_noise * rng.randn(n, n_features).astype(np.float32)
        self.y = y
        self.classes = list(range(n_classes))

        perm = rng.permutation(n)
        n_tr, n_va = int(train_frac * n), int(val_frac * n)
        self.train_mask, self.val_mask, self.test_mask = _masks_from_indices(
            n, perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:])

# --------------------------------------------------------------------------
# ogbn-arxiv
# --------------------------------------------------------------------------
def _arxiv_file(root, rel):
    """root/rel.csv.gz or root/rel.csv, whichever exists, else None."""
    for ext in (".csv.gz", ".csv"):
        p = Path(root) / (rel + ext)
        if p.is_file():
            return p
    return None
    
class ArxivDataset(GraphDataset):
    def __init__(
        self,
        path: Optional[str] = None,
        transforms: Optional[List] = None,
    ):
        """
        ogbn-arxiv (169,343 papers, 1.17M directed citations, 128-d features, 40 classes), read
        from the pre-downloaded OGB folder `path` (default data/ogbn_arxiv).

        The split is OGB's fixed time-based one (train: papers up to 2017, val: 2018,
        test: 2019 onwards), so there is no seed or split-size argument.
        Attributes: same as CoraDataset (adj, X, y, classes, masks).
        Features are dense word2vec averages (can be negative): use prepare_graph(row_norm=False).
        """
        super().__init__(transforms)
        import pandas as pd                                   # fast CSV parsing (169k x 128 floats)

        root = Path(path) if path is not None else ARXIV_DIR
        files = {rel: _arxiv_file(root, rel) for rel in ARXIV_FILES}
        missing = [rel for rel, p in files.items() if p is None]
        if missing:
            raise FileNotFoundError(
                f"ogbn-arxiv not found under {root}; missing: {', '.join(missing)} "
                f"(expected .csv.gz or .csv). Download it separately; this class never downloads.")

        def read(rel, dtype):
            return pd.read_csv(files[rel], header=None, dtype=dtype).to_numpy()

        self.X = np.ascontiguousarray(read("raw/node-feat", np.float32))
        self.y = read("raw/node-label", np.int64).reshape(-1)
        n = self.X.shape[0]
        assert self.y.shape[0] == n, "node-feat and node-label disagree on N"

        edges = read("raw/edge", np.int64)                    # (E, 2): src cites dst
        assert edges.min() >= 0 and edges.max() < n, "edge index out of range"
        self.adj = _normalize_edges(edges[:, 0], edges[:, 1], n)   # symmetrized + self-loops + normalized

        self.classes = list(range(int(self.y.max()) + 1))
        self.train_mask, self.val_mask, self.test_mask = _masks_from_indices(
            n, read("split/time/train", np.int64).reshape(-1),
            read("split/time/valid", np.int64).reshape(-1),
            read("split/time/test", np.int64).reshape(-1))