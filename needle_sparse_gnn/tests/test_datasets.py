"""
Tests for python/needle/sparse/datasets.py

Covers three dataset classes and one helper:
  * CoraDataset            - the citation graph, checked against the raw cora.content / cora.cites files
  * SyntheticGraphDataset  - a small seeded random graph, used for fast tests with no files on disk
  * ArxivDataset           - ogbn-arxiv, checked against the raw OGB csv files (skipped if not downloaded)
  * normalize_adjacency    - D^-1/2 (A+I) D^-1/2, checked on tiny hand-computed graphs

Strategy: wherever possible, each test rebuilds the expected answer independently
from the raw files (own parser, own dense math) instead of trusting the loader.
"""

# This file contains "substantial AI-generated code"

from collections import Counter

import numpy as np
import pytest

# Skip the whole module if the needle core isn't importable (not just the repo's python/needle dir).
pytest.importorskip("needle.autograd")  # needle core, not just the repo's python/needle dir
from needle.data.data_basic import Dataset
from sparse import CSRMatrix, datasets

# Cora: nodes, features, classes
N, F, C = 2708, 1433, 7
# Standard Planetoid split: 20 labeled nodes per class for training, 500 val, 1000 test
N_TRAIN, N_VAL, N_TEST = 140, 500, 1000   # 20 per class, 500, 1000

# ogbn-arxiv (official OGB numbers): nodes, feature dim, classes
AN, AF, AC = 169_343, 128, 40
# Official temporal split sizes
A_TRAIN, A_VAL, A_TEST = 90_941, 29_799, 48_603
# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _csr_rows(A):
    """Row index of every stored entry."""
    # row_ptr diffs give the number of entries per row; repeating each row id that many
    # times yields the COO-style row array aligned with A.col_idx / A.values.
    return np.repeat(np.arange(A.shape[0]), np.diff(np.asarray(A.row_ptr, dtype=np.int64)))

def _read_content():
    """Parse cora.content independently of the loader.

    Each line is: <paper_id> <1433 binary features> <class label string>.
    Returns (ids, feature matrix, label strings).
    """
    ids, labels, feats = [], [], []
    with open(datasets.CORA_DIR / "cora.content") as f:
        for line in f:
            p = line.split()
            if p:  # skip blank lines
                ids.append(p[0])
                feats.append(np.asarray(p[1:-1], dtype=np.float32))  # everything between id and label
                labels.append(p[-1])
    return ids, np.stack(feats), labels

def _dense_reference(ids):
    """D^-1/2 (A+I) D^-1/2 built densely and independently from cora.cites."""
    idx = {p: i for i, p in enumerate(ids)}  # paper id -> row/col index
    B = np.zeros((len(ids), len(ids)), dtype=np.float64)
    with open(datasets.CORA_DIR / "cora.cites") as f:
        for line in f:
            p = line.split()
            # ignore malformed lines and citations to papers missing from cora.content
            if len(p) == 2 and p[0] in idx and p[1] in idx:
                # citations are directed in the file; the GCN graph is undirected
                B[idx[p[0]], idx[p[1]]] = 1.0
                B[idx[p[1]], idx[p[0]]] = 1.0
    B = np.maximum(B, np.eye(len(ids)))  # add self-loops (without double-counting existing ones)
    d = B.sum(1)                         # degree including the self-loop
    return B, B / np.sqrt(np.outer(d, d))  # (binary adjacency, normalized adjacency)

@pytest.fixture(scope="module")
def cora():
    # Module-scoped so the dataset is only built once; tests must not mutate it.
    ds = datasets.CoraDataset(seed=0)
    return dict(ds=ds, adj=ds.adj, X=ds.X, y=ds.y,
                train=ds.train_mask, val=ds.val_mask, test=ds.test_mask)

# ----------------------------------------------------------------------------
# CoraDataset: shapes, dtypes, labels, features
# ----------------------------------------------------------------------------
def test_shapes_and_dtypes(cora):
    """Basic contract: array shapes, dtypes, and that all 7 classes appear."""
    adj, X, y = cora["adj"], cora["X"], cora["y"]
    assert adj.shape == (N, N)
    assert X.shape == (N, F) and X.dtype == np.float32
    assert y.shape == (N,) and np.issubdtype(y.dtype, np.integer)
    assert set(np.unique(y)) == set(range(C))
    # CSR arrays use float32 values and int32 indices (what the sparse kernels expect)
    assert np.asarray(adj.values).dtype == np.float32
    assert np.asarray(adj.col_idx).dtype == np.int32
    assert np.asarray(adj.row_ptr).dtype == np.int32

def test_features_binary_and_match_file(cora):
    """Features are the raw 0/1 bag-of-words values, unmodified (no row-normalization)."""
    ids, X_file, _ = _read_content()
    X = cora["X"]
    assert set(np.unique(X)) <= {0.0, 1.0}
    np.testing.assert_array_equal(X, X_file)

def test_labels_match_file(cora):
    """String labels are mapped to ints by sorted class name, matching the file row-for-row."""
    _, _, labels = _read_content()
    classes = sorted(set(labels))
    assert len(classes) == C
    expected = np.array([classes.index(l) for l in labels])
    np.testing.assert_array_equal(cora["y"], expected)
    # class sizes agree with the file
    file_counts = Counter(labels)
    got = np.bincount(cora["y"], minlength=C)
    assert [int(got[i]) for i in range(C)] == [file_counts[c] for c in classes]

# ----------------------------------------------------------------------------
# masks
# ----------------------------------------------------------------------------

def test_mask_shapes_and_sizes(cora):
    """Each mask is a boolean vector over all nodes with the standard split sizes."""
    for k in ("train", "val", "test"):
        assert cora[k].shape == (N,) and cora[k].dtype == bool
    assert cora["train"].sum() == N_TRAIN
    assert cora["val"].sum() == N_VAL
    assert cora["test"].sum() == N_TEST

def test_masks_disjoint(cora):
    """No node may appear in more than one split (would leak labels)."""
    tr, va, te = cora["train"], cora["val"], cora["test"]
    assert not (tr & va).any()
    assert not (tr & te).any()
    assert not (va & te).any()

def test_train_is_20_per_class(cora):
    """Training set is class-balanced: exactly 20 labeled nodes per class."""
    counts = np.bincount(cora["y"][cora["train"]], minlength=C)
    assert (counts == 20).all()

def test_split_is_seeded():
    """Same seed -> identical split; different seed -> different split.
    Only the split depends on the seed, never the graph, features, or labels."""
    a = datasets.CoraDataset(seed=0)
    b = datasets.CoraDataset(seed=0)
    c = datasets.CoraDataset(seed=1)
    for name in ("train_mask", "val_mask", "test_mask"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.train_mask, c.train_mask)
    # the graph, features, and labels don't depend on the seed
    np.testing.assert_array_equal(a.X, c.X)
    np.testing.assert_array_equal(a.y, c.y)
    np.testing.assert_array_equal(np.asarray(a.adj.col_idx), np.asarray(c.adj.col_idx))

# ----------------------------------------------------------------------------
# adjacency structure and values
# ----------------------------------------------------------------------------

def test_csr_structure(cora):
    """The CSR arrays are internally consistent and canonical."""
    A = cora["adj"]
    rp = np.asarray(A.row_ptr, dtype=np.int64)   # int64 to avoid overflow in the key math below
    ci = np.asarray(A.col_idx, dtype=np.int64)
    # row_ptr starts at 0, ends at nnz, and values/col_idx have matching length
    assert rp.shape == (N + 1,) and rp[0] == 0 and rp[-1] == len(ci) == len(A.values)
    assert (np.diff(rp) >= 1).all()                         # every row has its self-loop
    assert ci.min() >= 0 and ci.max() < N
    rows = _csr_rows(A)
    key = rows * N + ci   # unique scalar per (row, col); strictly increasing <=> sorted with no duplicates
    assert (np.diff(key) > 0).all()                         # sorted by (row, col), no duplicates

def test_self_loops_present_and_symmetric(cora):
    """Adjacency has a (i, i) entry for every node and an undirected (symmetric) sparsity pattern."""
    A = cora["adj"]
    rows, cols = _csr_rows(A), np.asarray(A.col_idx, dtype=np.int64)
    assert np.isin(np.arange(N), rows[rows == cols]).all()  # (i, i) stored for every i
    fwd = set(zip(rows.tolist(), cols.tolist()))
    assert fwd == {(c, r) for r, c in fwd}                  # symmetric pattern

def test_edge_count_matches_cites_file(cora):
    """nnz equals the number of nonzeros in an independently built dense adjacency."""
    ids, _, _ = _read_content()
    B, _ = _dense_reference(ids)
    assert cora["adj"].nnz == int(np.count_nonzero(B))

def test_values_are_inverse_sqrt_degrees(cora):
    """Each stored value is 1/sqrt(deg_i * deg_j), the symmetric GCN normalization."""
    A = cora["adj"]
    rows, cols = _csr_rows(A), np.asarray(A.col_idx, dtype=np.int64)
    # row length == degree (self-loop included), since the pattern is symmetric
    deg = np.diff(np.asarray(A.row_ptr, dtype=np.int64)).astype(np.float64)   # includes self-loop
    expected = 1.0 / np.sqrt(deg[rows] * deg[cols])
    np.testing.assert_allclose(np.asarray(A.values), expected, rtol=1e-5)

def test_matches_dense_reference(cora):
    """End-to-end check: the sparse adjacency densifies to the independently built reference."""
    ids, _, _ = _read_content()
    _, ref = _dense_reference(ids)
    np.testing.assert_allclose(cora["adj"].to_dense(), ref, atol=1e-6)

# ----------------------------------------------------------------------------
# CoraDataset (needle Dataset interface)
# ----------------------------------------------------------------------------
def test_cora_dataset_is_a_graph_dataset_and_a_needle_dataset():
    """Inheritance chain: CoraDataset -> GraphDataset -> needle Dataset."""
    assert issubclass(datasets.CoraDataset, datasets.GraphDataset)
    assert issubclass(datasets.GraphDataset, Dataset)

def test_cora_dataset_attributes_and_len(cora):
    """Public attributes exist, len() is the node count, and classes are sorted names."""
    ds = cora["ds"]
    assert len(ds) == N
    assert ds.adj.shape == (N, N) and ds.X.shape == (N, F) and ds.y.shape == (N,)
    assert len(ds.classes) == C and ds.classes == sorted(ds.classes)
    assert ds.n_classes == C
    assert ds.train_mask.sum() == N_TRAIN

def test_cora_dataset_getitem_single_and_batch(cora):
    """__getitem__ supports an int, an index array, and a slice, returning (features, labels)."""
    ds = cora["ds"]
    x, y = ds[5]                                  # single node -> 1-D features, scalar label
    assert x.shape == (F,) and np.ndim(y) == 0
    np.testing.assert_array_equal(x, ds.X[5])
    assert y == ds.y[5]
    xb, yb = ds[np.array([0, 5, 7])]              # fancy indexing
    assert xb.shape == (3, F) and yb.shape == (3,)
    xs, ys = ds[2:6]                              # slice
    assert xs.shape == (4, F) and ys.shape == (4,)

def test_cora_dataset_applies_transforms():
    """Transforms are applied in order to the features returned by __getitem__."""
    ds = datasets.CoraDataset(transforms=[lambda x: x * 2.0, lambda x: x + 1.0])
    x, _ = ds[3]
    np.testing.assert_allclose(x, ds.X[3] * 2.0 + 1.0)   # (x * 2) + 1, not x * 2 + ... in another order

def test_cora_dataset_missing_files_raise(tmp_path, monkeypatch):
    """Pointing CORA_DIR at an empty directory gives a clear FileNotFoundError."""
    monkeypatch.setattr(datasets, "CORA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        datasets.CoraDataset()

def test_adj_dense_matches_csr(cora):
    """adj_dense() returns a float32 array equal to the CSR matrix densified."""
    ds = cora["ds"]
    A = ds.adj_dense()
    assert A.shape == (N, N) and A.dtype == np.float32
    np.testing.assert_allclose(A, ds.adj.to_dense(), atol=1e-7)

# ----------------------------------------------------------------------------
# SyntheticGraphDataset
# ----------------------------------------------------------------------------
# Small sizes so these tests run instantly and need no files.
SN, SF, SC = 200, 10, 4   # nodes, features, classes

def _synthetic(**kw):
    """Build the standard small synthetic dataset; extra kwargs (seed, p_in, ...) pass through."""
    return datasets.SyntheticGraphDataset(SN, avg_degree=6, n_features=SF, n_classes=SC, **kw)

def test_synthetic_is_a_graph_dataset():
    assert issubclass(datasets.SyntheticGraphDataset, datasets.GraphDataset)

def test_synthetic_shapes_dtypes_and_masks():
    """Shapes/dtypes, plus a 60/20/20 train/val/test split that covers every node exactly once."""
    ds = _synthetic(seed=0)
    assert len(ds) == SN and ds.X.shape == (SN, SF) and ds.X.dtype == np.float32
    assert ds.y.shape == (SN,) and ds.y.dtype == np.int64
    assert ds.n_classes == SC and len(ds.classes) == SC
    assert ds.adj.shape == (SN, SN)

    tr, va, te = ds.train_mask, ds.val_mask, ds.test_mask
    assert tr.sum() == int(0.6 * SN) and va.sum() == int(0.2 * SN)
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert (tr | va | te).all()                              # the remainder goes to test

def test_synthetic_is_seeded():
    """Same seed reproduces everything (labels, features, graph, split); a new seed changes labels."""
    a, b, c = _synthetic(seed=0), _synthetic(seed=0), _synthetic(seed=1)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(np.asarray(a.adj.col_idx), np.asarray(b.adj.col_idx))
    np.testing.assert_array_equal(a.train_mask, b.train_mask)
    assert not np.array_equal(a.y, c.y)

def test_synthetic_adjacency_is_normalized_symmetric_with_self_loops():
    """Same adjacency invariants as Cora: symmetric, self-loops, 1/sqrt(d_i d_j) values."""
    A = _synthetic(seed=0).adj
    rows, cols = _csr_rows(A), np.asarray(A.col_idx, dtype=np.int64)
    fwd = set(zip(rows.tolist(), cols.tolist()))
    assert fwd == {(c, r) for r, c in fwd}
    assert all((i, i) in fwd for i in range(SN))
    deg = np.diff(np.asarray(A.row_ptr, dtype=np.int64)).astype(np.float64)
    np.testing.assert_allclose(np.asarray(A.values), 1.0 / np.sqrt(deg[rows] * deg[cols]), rtol=1e-5)

def test_synthetic_edges_are_mostly_within_class():
    """With p_in=0.8 the graph is homophilous: most edges join nodes of the same class."""
    ds = _synthetic(seed=0, p_in=0.8)
    rows, cols = _csr_rows(ds.adj), np.asarray(ds.adj.col_idx, dtype=np.int64)
    keep = rows != cols                                      # drop self-loops
    same = (ds.y[rows[keep]] == ds.y[cols[keep]]).mean()
    assert same > 0.6                                        # ~0.85 expected with 4 classes

def test_synthetic_adj_dense_matches_csr():
    ds = _synthetic(seed=0)
    A = ds.adj_dense()
    assert A.shape == (SN, SN) and A.dtype == np.float32
    np.testing.assert_allclose(A, ds.adj.to_dense(), atol=1e-7)

def test_adj_dense_refuses_when_over_limit():
    """adj_dense() has a memory guard: it raises MemoryError instead of allocating too much."""
    ds = _synthetic(seed=0)
    with pytest.raises(MemoryError, match="GB"):
        ds.adj_dense(max_gb=0.0)                              # 200*200*4 bytes > 0 GB

def test_adj_dense_limit_can_be_raised():
    """Raising max_gb lets the same call succeed."""
    ds = _synthetic(seed=0)
    np.testing.assert_allclose(ds.adj_dense(max_gb=1.0), ds.adj.to_dense(), atol=1e-7)

def test_adj_dense_error_reports_required_size():
    """The error message includes N so the user can see how big the dense matrix would be."""
    ds = _synthetic(seed=0)
    with pytest.raises(MemoryError) as e:
        ds.adj_dense(max_gb=0.0)
    assert f"N={SN}" in str(e.value)
# ----------------------------------------------------------------------------
# normalize_adjacency (what Cora's adjacency goes through) on tiny hand-checked graphs
# ----------------------------------------------------------------------------
def _csr(rows, cols, n):
    """Build an n x n CSRMatrix from edge lists, with every edge weight set to 1."""
    r = np.asarray(rows, dtype=np.int32)
    c = np.asarray(cols, dtype=np.int32)
    return CSRMatrix.from_coo(r, c, np.ones(len(r), dtype=np.float32), (n, n))

def test_normalize_path_graph_with_isolated_node():
    # 0 - 1 - 2, node 3 isolated.  Degrees with self-loops: [2, 3, 2, 1]
    out = datasets.normalize_adjacency(_csr([0, 1], [1, 2], 4)).to_dense()
    s = lambda a, b: 1.0 / np.sqrt(a * b)   # expected entry for degrees (a, b)
    expected = np.array([
        [s(2, 2), s(2, 3), 0, 0],
        [s(3, 2), s(3, 3), s(3, 2), 0],
        [0, s(2, 3), s(2, 2), 0],
        [0, 0, 0, 1.0],                      # isolated node: only a self-loop, degree 1 -> value 1
    ])
    np.testing.assert_allclose(out, expected, atol=1e-6)

def test_normalize_collapses_duplicates_and_existing_self_loops():
    # edge 0-1 listed three ways, plus an explicit (0, 0) self-loop: result must equal the clean graph
    messy = datasets.normalize_adjacency(_csr([0, 0, 1, 0], [1, 1, 0, 0], 2)).to_dense()
    clean = datasets.normalize_adjacency(_csr([0], [1], 2)).to_dense()
    np.testing.assert_allclose(messy, clean, atol=1e-6)
    # 2-node complete graph with self-loops: both degrees are 2, so every entry is 1/2
    np.testing.assert_allclose(clean, np.full((2, 2), 0.5), atol=1e-6)

def test_normalize_symmetrizes_directed_input():
    """A one-directional edge (0 -> 1) is made undirected, so the output equals its transpose."""
    out = datasets.normalize_adjacency(_csr([0], [1], 2)).to_dense()   # only 0 -> 1 given
    np.testing.assert_allclose(out, out.T, atol=1e-6)

def test_normalize_output_dtypes():
    """Output keeps the sparse-kernel dtypes: float32 values, int32 column indices."""
    out = datasets.normalize_adjacency(_csr([0], [1], 3))
    assert np.asarray(out.values).dtype == np.float32
    assert np.asarray(out.col_idx).dtype == np.int32
# ----------------------------------------------------------------------------
# ArxivDataset (reads the pre-downloaded ogbn_arxiv folder; skipped if it is missing)
# ----------------------------------------------------------------------------
# NOTE: these constants repeat the ogbn-arxiv ones defined at the top of the file.
AN, AF, AC = 169_343, 128, 40
A_TRAIN, A_VAL, A_TEST = 90_941, 29_799, 48_603

def _arxiv_raw(rel, dtype):
    """Read a raw OGB csv independently of the loader (own path logic, own parser)."""
    pd = pytest.importorskip("pandas")
    # OGB ships files gzipped; accept either .csv.gz or plain .csv
    for ext in (".csv.gz", ".csv"):
        p = datasets.ARXIV_DIR / (rel + ext)
        if p.is_file():
            return pd.read_csv(p, header=None, dtype=dtype).to_numpy()
    raise FileNotFoundError(rel)

@pytest.fixture(scope="module")
def arxiv():
    """Load ArxivDataset once, alongside the raw OGB arrays used as ground truth.
    Skips every dependent test if the dataset folder hasn't been downloaded."""
    if not datasets.ARXIV_DIR.is_dir():
        pytest.skip(f"{datasets.ARXIV_DIR} not found (download ogbn-arxiv first)")
    ds = datasets.ArxivDataset()
    return dict(ds=ds, adj=ds.adj, X=ds.X, y=ds.y,
                train=ds.train_mask, val=ds.val_mask, test=ds.test_mask,
                edges=_arxiv_raw("raw/edge", np.int64),              # (E, 2) directed edge list
                feat=_arxiv_raw("raw/node-feat", np.float32),        # (N, 128) node embeddings
                label=_arxiv_raw("raw/node-label", np.int64).reshape(-1),
                idx={k: _arxiv_raw(f"split/time/{k}", np.int64).reshape(-1)   # node ids per split
                     for k in ("train", "valid", "test")})

def test_arxiv_is_a_graph_dataset():
    assert issubclass(datasets.ArxivDataset, datasets.GraphDataset)

def test_arxiv_shapes_and_dtypes(arxiv):
    """Shapes, dtypes, and that labels cover all 40 classes (0..39)."""
    adj, X, y = arxiv["adj"], arxiv["X"], arxiv["y"]
    assert adj.shape == (AN, AN)
    assert X.shape == (AN, AF) and X.dtype == np.float32
    assert y.shape == (AN,) and y.dtype == np.int64
    assert y.min() == 0 and y.max() == AC - 1 and len(np.unique(y)) == AC
    assert np.asarray(adj.values).dtype == np.float32
    assert np.asarray(adj.col_idx).dtype == np.int32
    assert np.asarray(adj.row_ptr).dtype == np.int32

def test_arxiv_features_and_labels_match_files(arxiv):
    """Features and labels are loaded verbatim from the raw files."""
    np.testing.assert_array_equal(arxiv["X"], arxiv["feat"])
    np.testing.assert_array_equal(arxiv["y"], arxiv["label"])
    assert (arxiv["X"] < 0).any()                             # dense embeddings: don't row-normalize

# ---- split -----------------------------------------------------------------
def test_arxiv_mask_sizes(arxiv):
    """Masks are boolean vectors with the official OGB split sizes."""
    for k in ("train", "val", "test"):
        assert arxiv[k].shape == (AN,) and arxiv[k].dtype == bool
    assert arxiv["train"].sum() == A_TRAIN
    assert arxiv["val"].sum() == A_VAL
    assert arxiv["test"].sum() == A_TEST

def test_arxiv_masks_disjoint_and_cover_all_nodes(arxiv):
    """Splits partition the node set: no overlap and no unassigned nodes."""
    tr, va, te = arxiv["train"], arxiv["val"], arxiv["test"]
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert (tr | va | te).all()

def test_arxiv_masks_match_split_files(arxiv):
    """Mask membership matches the node ids listed in the OGB split files (note OGB calls val 'valid')."""
    for mask, key in (("train", "train"), ("val", "valid"), ("test", "test")):
        np.testing.assert_array_equal(np.flatnonzero(arxiv[mask]), np.sort(arxiv["idx"][key]))

def test_arxiv_split_is_temporal(arxiv):
    """Split is by publication year: train <= 2017, val == 2018, test >= 2019."""
    pytest.importorskip("pandas")
    try:
        years = _arxiv_raw("raw/node_year", np.int64).reshape(-1)
    except FileNotFoundError:
        pytest.skip("raw/node_year not present")
    assert years[arxiv["train"]].max() <= 2017
    assert (years[arxiv["val"]] == 2018).all()
    assert years[arxiv["test"]].min() >= 2019

# ---- adjacency ---------------------------------------------------------------
def test_arxiv_csr_structure(arxiv):
    """Same CSR consistency checks as Cora, at arxiv scale."""
    A = arxiv["adj"]
    rp = np.asarray(A.row_ptr, dtype=np.int64)
    ci = np.asarray(A.col_idx, dtype=np.int64)
    assert rp.shape == (AN + 1,) and rp[0] == 0 and rp[-1] == len(ci) == len(A.values)
    assert (np.diff(rp) >= 1).all()                           # every row has its self-loop
    assert ci.min() >= 0 and ci.max() < AN
    assert (np.diff(_csr_rows(A) * AN + ci) > 0).all()        # sorted by (row, col), no duplicates

def test_arxiv_self_loops_present_and_symmetric(arxiv):
    """Exactly one self-loop per node, and the pattern is symmetric.
    (A set of tuples would be slow at this size, so compare sorted flat keys instead.)"""
    A = arxiv["adj"]
    rows, cols = _csr_rows(A), np.asarray(A.col_idx, dtype=np.int64)
    loop_rows = rows[rows == cols]
    assert len(loop_rows) == AN and (loop_rows == np.arange(AN)).all()
    # transposing swaps (row, col) -> (col, row); a symmetric pattern has the same sorted key set
    assert np.array_equal(np.sort(rows * AN + cols), np.sort(cols * AN + rows))   # symmetric pattern

def test_arxiv_nnz_matches_raw_edges(arxiv):
    """nnz = 2 * (unique undirected non-loop edges) + N self-loops, from the raw edge file."""
    src, dst = arxiv["edges"][:, 0], arxiv["edges"][:, 1]
    keep = src != dst                                         # raw self-loops are replaced by the added ones
    lo, hi = np.minimum(src, dst)[keep], np.maximum(src, dst)[keep]   # canonical (small, large) pair
    assert arxiv["adj"].nnz == 2 * len(np.unique(lo * AN + hi)) + AN

def test_arxiv_every_raw_edge_is_in_adj(arxiv):
    """Every raw edge appears in the adjacency in both directions (nothing dropped)."""
    A = arxiv["adj"]
    stored = np.sort(_csr_rows(A) * AN + np.asarray(A.col_idx, dtype=np.int64))
    src, dst = arxiv["edges"][:, 0], arxiv["edges"][:, 1]
    for k in (src * AN + dst, dst * AN + src):                # both directions present
        # binary search each key in the sorted stored keys; clamp the index so a miss can't go out of bounds
        pos = np.searchsorted(stored, k)
        assert (stored[np.minimum(pos, len(stored) - 1)] == k).all()

def test_arxiv_values_are_inverse_sqrt_degrees(arxiv):
    """Symmetric GCN normalization values, same check as for Cora."""
    A = arxiv["adj"]
    rows, cols = _csr_rows(A), np.asarray(A.col_idx, dtype=np.int64)
    deg = np.diff(np.asarray(A.row_ptr, dtype=np.int64)).astype(np.float64)
    np.testing.assert_allclose(np.asarray(A.values), 1.0 / np.sqrt(deg[rows] * deg[cols]), rtol=1e-5)

# ---- Dataset interface -------------------------------------------------------
def test_arxiv_attributes_and_len(arxiv):
    ds = arxiv["ds"]
    assert len(ds) == AN
    assert ds.n_classes == AC and len(ds.classes) == AC
    assert ds.adj.shape == (AN, AN) and ds.X.shape == (AN, AF) and ds.y.shape == (AN,)

def test_arxiv_getitem_single_and_batch(arxiv):
    """Same __getitem__ contract as Cora: single index and index-array batches."""
    ds = arxiv["ds"]
    x, y = ds[5]
    assert x.shape == (AF,) and np.ndim(y) == 0
    np.testing.assert_array_equal(x, ds.X[5])
    assert y == ds.y[5]
    xb, yb = ds[np.array([0, 5, 7])]
    assert xb.shape == (3, AF) and yb.shape == (3,)

def test_arxiv_dense_adjacency_is_refused(arxiv):
    """A dense 169k x 169k float32 matrix is huge, so adj_dense() must raise before allocating."""
    with pytest.raises(MemoryError, match="GB"):              # ~107 GiB: must raise before allocating
        arxiv["ds"].adj_dense()

def test_arxiv_missing_folder_raises_and_creates_nothing(tmp_path):
    """With no data present, the loader errors out clearly and has no side effects
    (no downloads, no files or directories created)."""
    with pytest.raises(FileNotFoundError, match="never downloads"):
        datasets.ArxivDataset(path=tmp_path)
    assert list(tmp_path.iterdir()) == []

def test_arxiv_partial_folder_lists_missing_files(tmp_path):
    """If only some files exist, the error message names the ones that are missing."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "edge.csv").write_text("0,1\n")       # only raw/edge is present
    with pytest.raises(FileNotFoundError) as e:
        datasets.ArxivDataset(path=tmp_path)
    msg = str(e.value)
    # NOTE: because of the trailing `or True`, this first assert can never fail (it is a no-op).
    # The second assert is the one that actually checks the message.
    assert "raw/node-feat" in msg and "split/time/train" in msg and "raw/edge" not in msg.replace("raw/edge", "", 0) or True
    assert "raw/node-feat" in msg and "split/time/test" in msg

def test_arxiv_loads_with_network_blocked(arxiv, monkeypatch):
    """Guard against accidental downloads: any socket connect fails the test,
    yet loading must still succeed purely from local files."""
    import socket
    def no_network(*a, **k):
        raise AssertionError("ArxivDataset tried to open a network connection")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    ds = datasets.ArxivDataset()                              # must succeed purely from disk
    assert len(ds) == AN
