"""
Tests for apps/train_gcn.py, and for the GCN layers (python/needle/sparse/layers.py) and
models (apps/models.py) that it trains.

All tests run on a small synthetic graph and compare against numpy references or against
the dense implementation, so they are fast.

Layout of this file:
  1. helpers / fixtures
  2. layers        - GCNLayer (sparse) and DenseGCNLayer vs. numpy and vs. each other
  3. models        - GCN and DenseGCN: shapes, parameters, dropout, sparse/dense agreement
  4. train_gcn.py helpers - row_normalize, make_targets, nll, accuracy
  5. prepare_graph - bundling a dataset into device tensors
  6. epoch / evaluate - one training or eval pass, memory tracking
  7. train_gcn     - the full training loop (convergence, timing, early stopping)
  8. CLI helpers   - build_dataset, pick_device
"""

# This file contains "substantial AI-generated code"

import argparse
import os

import numpy as np
import pytest

pytest.importorskip("needle.autograd")  # needle core, not just the repo's python/needle dir
import needle as ndl
from needle import ops, optim
from needle.autograd import Tensor

from sparse import CSRMatrix, datasets
from sparse.layers import GCNLayer
from apps import train_gcn as tg
from apps.models import GCN, DenseGCN

# DenseGCNLayer may live in either module depending on how far the refactor has gotten.
try:
    from sparse.layers import DenseGCNLayer
except ImportError:  # DenseGCNLayer still lives in apps/models.py
    from apps.models import DenseGCNLayer

# Device is chosen at runtime (override with NEEDLE_DEVICE=cpu|cuda|auto), never hard-coded.
DEVICE = tg.pick_device(os.environ.get("NEEDLE_DEVICE", "auto"))   # cpu / cuda / auto
# Tolerances: tight for a single op, looser after several optimizer steps because
# float32 rounding differences between sparse and dense paths accumulate.
RTOL, ATOL = 1e-4, 1e-5            # single forward / backward vs numpy
PRTOL, PATOL = 1e-3, 1e-5          # after several optimizer steps (float32 drift)

SN, SF, SC, SH = 120, 16, 3, 8     # small synthetic graph: nodes, features, classes, hidden

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _T(a, requires_grad=False):
    """numpy array -> float32 needle Tensor on the test device."""
    return Tensor(np.asarray(a, dtype=np.float32), device=DEVICE, dtype="float32",
                  requires_grad=requires_grad)


def _by_shape(params, shape):
    """Return the single parameter with the given shape (fails if zero or several match).
    Lets tests locate weights without depending on parameter ordering."""
    match = [p for p in params if tuple(p.shape) == tuple(shape)]
    assert len(match) == 1, f"expected exactly one parameter of shape {shape}"
    return match[0]


def _weight_and_bias(layer, in_dim, out_dim):
    """Find a layer's weight by its shape; the remaining parameter (if any) is the bias."""
    params = layer.parameters()
    W = _by_shape(params, (in_dim, out_dim))
    rest = [p for p in params if p is not W]
    return W, (rest[0] if rest else None)


def _copy_params(src, dst):
    """Copy parameter values src -> dst (same architecture, same parameter order)."""
    ps, pd = src.parameters(), dst.parameters()
    assert [tuple(p.shape) for p in ps] == [tuple(p.shape) for p in pd]
    for a, b in zip(ps, pd):
        # assign a fresh Tensor holding a copy, so the two models don't share memory
        b.data = Tensor(a.numpy().copy(), device=DEVICE, dtype="float32")


def _snapshot(model):
    """Copy of every parameter as numpy arrays, for before/after comparisons."""
    return [p.numpy().copy() for p in model.parameters()]


def _graph(ds, dense):
    """Package a dataset for training, with a dense or sparse adjacency."""
    # row_norm=False: synthetic features have negative entries, row-normalizing them is meaningless
    return tg.prepare_graph(ds, dense=dense, device=DEVICE, row_norm=False)


def _build(kind, hidden=SH, dropout=0.0, bias=False):
    """Construct a 2-layer GCN of the given kind ('sparse' or 'dense') with the test dimensions."""
    cls = GCN if kind == "sparse" else DenseGCN
    return cls(SF, hidden, SC, dropout=dropout, bias=bias, device=DEVICE)


def _model_pair(dropout=0.0, bias=False, seed=0):
    """Sparse and dense GCN with identical parameters."""
    np.random.seed(seed)   # seeds the random weight init
    sp, de = _build("sparse", dropout=dropout, bias=bias), _build("dense", dropout=dropout, bias=bias)
    _copy_params(sp, de)   # overwrite the dense model's init so both start identical
    return sp, de


@pytest.fixture(scope="module")
def small():
    """Small planted-partition graph (p_in=0.9 makes it strongly homophilous, so it is easy to learn)."""
    return datasets.SyntheticGraphDataset(SN, avg_degree=6, n_features=SF, n_classes=SC,
                                          seed=0, p_in=0.9)


@pytest.fixture
def directed_adj():
    """Non-symmetric sparse matrix with an empty row (3) and an empty column (5)."""
    # Deliberately awkward: asymmetry catches transpose bugs in backward, and the empty
    # row/column catches edge cases in the sparse kernels.
    rng = np.random.RandomState(0)
    n = 12
    A = (rng.randn(n, n) * (rng.rand(n, n) < 0.3)).astype(np.float32)  # ~30% dense, random values
    A[3, :] = 0.0
    A[:, 5] = 0.0
    assert not np.allclose(A, A.T)
    return A


def _make_layer(kind, A_np, in_dim, out_dim, bias):
    """Return (layer, adjacency in the format that layer expects): CSRMatrix for sparse, Tensor for dense."""
    if kind == "sparse":
        return GCNLayer(in_dim, out_dim, bias=bias, device=DEVICE), CSRMatrix.from_dense(A_np)
    return DenseGCNLayer(in_dim, out_dim, bias=bias, device=DEVICE), _T(A_np)


# ----------------------------------------------------------------------------
# layers: GCNLayer (sparse) and DenseGCNLayer
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_layer_forward_and_grads_match_numpy(kind, directed_adj):
    """Forward is A @ (H @ W); gradients for W and H are checked against closed-form numpy."""
    A_np, n = directed_adj, directed_adj.shape[0]
    in_dim, out_dim = 5, 3
    rng = np.random.RandomState(1)
    H_np = rng.randn(n, in_dim).astype(np.float32)   # input node features
    R_np = rng.randn(n, out_dim).astype(np.float32)  # random weights used to build a scalar loss

    layer, A = _make_layer(kind, A_np, in_dim, out_dim, bias=False)
    W, bias = _weight_and_bias(layer, in_dim, out_dim)
    assert bias is None
    W_np = W.numpy()

    H = _T(H_np, requires_grad=True)
    out = layer(A, H)
    assert tuple(out.shape) == (n, out_dim)
    np.testing.assert_allclose(out.numpy(), A_np @ (H_np @ W_np), rtol=RTOL, atol=ATOL)

    # L = sum(out * R)  =>  dL/d(HW) = A^T R,  dL/dW = H^T A^T R,  dL/dH = A^T R W^T
    ops.summation(out * _T(R_np)).backward()
    G = A_np.T @ R_np   # gradient flowing into (H @ W); uses A^T because A is not symmetric
    np.testing.assert_allclose(W.grad.numpy(), H_np.T @ G, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(H.grad.numpy(), G @ W_np.T, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_layer_bias_is_added_to_every_row(kind, directed_adj):
    """The bias is added after propagation, so it shows up even in rows where A is all zeros."""
    A_np, n = directed_adj, directed_adj.shape[0]
    in_dim, out_dim = 5, 3
    H_np = np.random.RandomState(2).randn(n, in_dim).astype(np.float32)

    layer, A = _make_layer(kind, A_np, in_dim, out_dim, bias=True)
    W, b = _weight_and_bias(layer, in_dim, out_dim)
    assert b is not None
    # set the bias to a known constant (the default init may be zeros, which would hide bugs)
    b.data = Tensor(np.full(b.shape, 0.5, dtype=np.float32), device=DEVICE, dtype="float32")

    out = layer(A, _T(H_np)).numpy()
    expected = A_np @ (H_np @ W.numpy()) + 0.5
    np.testing.assert_allclose(out, expected, rtol=RTOL, atol=ATOL)
    # the empty row 3 therefore equals the bias alone
    np.testing.assert_allclose(out[3], np.full(out_dim, 0.5), atol=ATOL)


@pytest.mark.parametrize("bias", [False, True])
def test_sparse_and_dense_layers_have_same_parameter_shapes(bias):
    """Both layer types expose the same parameters (needed for _copy_params and fair comparisons)."""
    sp = GCNLayer(5, 3, bias=bias, device=DEVICE)
    de = DenseGCNLayer(5, 3, bias=bias, device=DEVICE)
    assert [tuple(p.shape) for p in sp.parameters()] == [tuple(p.shape) for p in de.parameters()]
    assert len(sp.parameters()) == (2 if bias else 1)  # weight, plus bias if enabled


def test_sparse_layer_matches_dense_layer_values_and_grads(directed_adj):
    """With identical weights and adjacency, sparse and dense layers give the same outputs and gradients."""
    A_np, n = directed_adj, directed_adj.shape[0]
    rng = np.random.RandomState(3)
    H_np = rng.randn(n, 5).astype(np.float32)
    R = _T(rng.randn(n, 3))

    sp, A_sp = _make_layer("sparse", A_np, 5, 3, bias=True)
    de, A_de = _make_layer("dense", A_np, 5, 3, bias=True)
    _copy_params(sp, de)

    # separate input tensors so each path accumulates its own .grad
    H_sp, H_de = _T(H_np, True), _T(H_np, True)
    out_sp, out_de = sp(A_sp, H_sp), de(A_de, H_de)
    np.testing.assert_allclose(out_sp.numpy(), out_de.numpy(), rtol=RTOL, atol=ATOL)

    ops.summation(out_sp * R).backward()
    ops.summation(out_de * R).backward()
    np.testing.assert_allclose(H_sp.grad.numpy(), H_de.grad.numpy(), rtol=RTOL, atol=ATOL)
    for a, b in zip(sp.parameters(), de.parameters()):
        np.testing.assert_allclose(a.grad.numpy(), b.grad.numpy(), rtol=RTOL, atol=ATOL)


# ----------------------------------------------------------------------------
# models: GCN and DenseGCN
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("bias,n_params", [(False, 2), (True, 4)])
@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_model_parameter_count(kind, bias, n_params):
    """Two layers -> 2 weights, plus 2 biases when bias=True."""
    assert len(_build(kind, bias=bias).parameters()) == n_params


@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_model_output_shape_and_log_probabilities(small, kind):
    """forward() gives (N, C) logits; predict_log_proba() gives valid log-probabilities equal to log_softmax(logits)."""
    np.random.seed(0)
    g = _graph(small, dense=(kind == "dense"))
    model = _build(kind)
    model.eval()
    logits = model(g.adj, g.X).numpy()
    lp = model.predict_log_proba(g.adj, g.X).numpy()

    assert logits.shape == (SN, SC) and lp.shape == (SN, SC)
    # log-probs are finite, <= 0 (small tolerance for rounding), and exponentiate to rows summing to 1
    assert np.isfinite(lp).all() and (lp <= 1e-6).all()
    np.testing.assert_allclose(np.exp(lp).sum(axis=1), np.ones(SN), rtol=1e-4)
    # predict_log_proba == log_softmax(forward)
    shifted = logits - logits.max(axis=1, keepdims=True)   # subtract the max for numerical stability
    expected = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    np.testing.assert_allclose(lp, expected, rtol=RTOL, atol=ATOL)


def test_sparse_forward_matches_numpy_reference(small):
    """Z = A relu(A X W0) W1, computed independently in numpy."""
    np.random.seed(0)
    g = _graph(small, dense=False)
    model = _build("sparse")
    model.eval()
    params = model.parameters()
    # layer 1 weight is (SF, SH), layer 2 weight is (SH, SC); distinct shapes let us tell them apart
    W0, W1 = _by_shape(params, (SF, SH)).numpy(), _by_shape(params, (SH, SC)).numpy()

    A, X = small.adj_dense(), small.X
    expected = A @ (np.maximum(A @ (X @ W0), 0.0) @ W1)
    np.testing.assert_allclose(model(g.adj, g.X).numpy(), expected, rtol=1e-3, atol=1e-5)


def test_sparse_and_dense_models_agree_in_eval(small):
    """Same weights + same graph => same logits and log-probs from the sparse and dense models."""
    sp, de = _model_pair()
    sp.eval(); de.eval()
    g_sp, g_de = _graph(small, False), _graph(small, True)
    np.testing.assert_allclose(sp(g_sp.adj, g_sp.X).numpy(), de(g_de.adj, g_de.X).numpy(),
                               rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(sp.predict_log_proba(g_sp.adj, g_sp.X).numpy(),
                               de.predict_log_proba(g_de.adj, g_de.X).numpy(), rtol=1e-3, atol=1e-5)


def test_sparse_and_dense_models_have_same_gradients(small):
    """Backprop through the full model (including the NLL loss) gives matching parameter gradients."""
    sp, de = _model_pair()
    g_sp, g_de = _graph(small, False), _graph(small, True)
    for model, g in ((sp, g_sp), (de, g_de)):
        model.train()
        tg.nll(model.predict_log_proba(g.adj, g.X), g.targets["train"]).backward()
    for a, b in zip(sp.parameters(), de.parameters()):
        np.testing.assert_allclose(a.grad.numpy(), b.grad.numpy(), rtol=PRTOL, atol=PATOL)


@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_dropout_active_only_in_train_mode(small, kind):
    """Eval is deterministic (two calls identical); train mode applies random dropout (two calls differ)."""
    np.random.seed(0)
    g = _graph(small, dense=(kind == "dense"))
    model = _build(kind, dropout=0.5)

    model.eval()
    np.testing.assert_array_equal(model(g.adj, g.X).numpy(), model(g.adj, g.X).numpy())
    model.train()
    assert not np.allclose(model(g.adj, g.X).numpy(), model(g.adj, g.X).numpy())


@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_dropout_zero_makes_train_equal_eval(small, kind):
    """With dropout=0 there is nothing random, so train and eval mode must produce the same output."""
    np.random.seed(0)
    g = _graph(small, dense=(kind == "dense"))
    model = _build(kind, dropout=0.0)
    model.train()
    out_train = model(g.adj, g.X).numpy()
    model.eval()
    np.testing.assert_allclose(out_train, model(g.adj, g.X).numpy(), rtol=RTOL, atol=ATOL)


# ----------------------------------------------------------------------------
# train_gcn.py helpers: row_normalize, make_targets, nll, accuracy
# ----------------------------------------------------------------------------
def test_row_normalize_rows_sum_to_one_and_zero_rows_stay_zero():
    """Each non-zero row is divided by its sum; an all-zero row stays zero (no divide-by-zero NaNs)."""
    X = np.array([[1, 1, 2], [0, 0, 0], [3, 0, 1]], dtype=np.float32)
    out = tg.row_normalize(X.copy())   # copy in case the function normalizes in place
    np.testing.assert_allclose(out, [[0.25, 0.25, 0.5], [0, 0, 0], [0.75, 0, 0.25]], atol=1e-6)


def test_make_targets_places_weight_on_masked_true_classes():
    """Targets are an (N, C) matrix with weight 1/(#masked nodes) at (i, y_i) for masked i, zero elsewhere.
    Multiplying log-probs by it and summing gives the mean NLL over the masked nodes."""
    y = np.array([0, 1, 2, 1])
    mask = np.array([True, False, True, True])   # node 1 is excluded
    T = tg.make_targets(y, mask, 3, DEVICE).numpy()
    expected = np.zeros((4, 3), dtype=np.float32)
    expected[0, 0] = expected[2, 2] = expected[3, 1] = 1.0 / 3   # 3 masked nodes -> weight 1/3 each
    np.testing.assert_allclose(T, expected, atol=1e-7)
    assert abs(T.sum() - 1.0) < 1e-6


def test_nll_matches_numpy_mean_nll_over_mask():
    """nll(log_probs, targets) equals the mean of -log p(true class) over the masked nodes."""
    rng = np.random.RandomState(0)
    n, c = 10, 4
    logits = rng.randn(n, c).astype(np.float32)
    lp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))   # log-softmax in numpy
    y = rng.randint(0, c, size=n)
    mask = rng.rand(n) < 0.5
    mask[0] = True   # guarantee a non-empty mask

    T = tg.make_targets(y, mask, c, DEVICE)
    got = tg.nll(_T(lp), T).numpy().item()
    expected = -lp[np.where(mask)[0], y[mask]].mean()
    np.testing.assert_allclose(got, expected, rtol=1e-5)


def test_nll_of_uniform_prediction_is_log_num_classes():
    """Sanity check: predicting uniformly over c classes costs exactly log(c) nats per node."""
    n, c = 8, 5
    y = np.arange(n) % c
    T = tg.make_targets(y, np.ones(n, dtype=bool), c, DEVICE)   # all nodes masked in
    lp = _T(np.full((n, c), -np.log(c)))                         # log(1/c) for every class
    np.testing.assert_allclose(tg.nll(lp, T).numpy().item(), np.log(c), rtol=1e-5)


def test_accuracy_respects_mask():
    """Accuracy is computed only over masked nodes."""
    lp = np.array([[0.0, -1.0], [-1.0, 0.0], [0.0, -1.0]])   # predictions: class 0, 1, 0
    y = np.array([0, 1, 1])                                   # node 2 is wrong (predicted 0, true 1)
    assert tg._accuracy(lp, y, np.array([True, True, False])) == 1.0           # wrong node masked out
    assert tg._accuracy(lp, y, np.array([True, True, True])) == pytest.approx(2 / 3)


# ----------------------------------------------------------------------------
# prepare_graph
# ----------------------------------------------------------------------------
def test_prepare_graph_sparse(small):
    """The sparse graph bundle has a CSR adjacency, device features, labels, and per-split targets."""
    g = _graph(small, dense=False)
    assert isinstance(g.adj, CSRMatrix) and g.adj.shape == (SN, SN)
    assert tuple(g.X.shape) == (SN, SF) and g.y.shape == (SN,)
    assert g.n_classes == SC
    assert set(g.masks) == set(g.targets) == {"train", "val", "test"}
    for split in ("train", "val", "test"):
        assert tuple(g.targets[split].shape) == (SN, SC)
        np.testing.assert_allclose(g.targets[split].numpy().sum(), 1.0, rtol=1e-5)  # weights sum to 1


def test_prepare_graph_dense_matches_sparse_adjacency(small):
    """dense=True gives a Tensor holding the same matrix as the CSR adjacency, densified."""
    g = _graph(small, dense=True)
    assert isinstance(g.adj, Tensor) and tuple(g.adj.shape) == (SN, SN)
    np.testing.assert_allclose(g.adj.numpy(), small.adj.to_dense(), atol=1e-7)


def test_prepare_graph_row_norm_flag():
    """row_norm=True normalizes feature rows to sum to 1; row_norm=False leaves features untouched."""
    ds = datasets.SyntheticGraphDataset(30, avg_degree=4, n_features=6, n_classes=2, seed=0)
    ds.X = np.abs(ds.X) + 0.1                     # non-negative so row sums are positive
    on = tg.prepare_graph(ds, dense=False, device=DEVICE, row_norm=True)
    off = tg.prepare_graph(ds, dense=False, device=DEVICE, row_norm=False)
    np.testing.assert_allclose(on.X.numpy().sum(axis=1), np.ones(30), rtol=1e-5)
    np.testing.assert_allclose(off.X.numpy(), ds.X, rtol=1e-6)

def test_prepare_graph_dense_propagates_memory_error_sparse_unaffected(small, monkeypatch):
    """Large graphs (e.g. arxiv) can't be densified: the MemoryError must reach the caller, and the sparse path must not touch adj_dense()."""
    def refuse(*a, **k):
        raise MemoryError("dense adjacency would need 107.0 GB (N=169343)")
    monkeypatch.setattr(small, "adj_dense", refuse)         # instance patch, undone after the test

    with pytest.raises(MemoryError, match="GB"):            # main() catches this and skips dense
        tg.prepare_graph(small, dense=True, device=DEVICE, row_norm=False)
    g = tg.prepare_graph(small, dense=False, device=DEVICE, row_norm=False)   # sparse never calls it
    assert isinstance(g.adj, CSRMatrix)
# ----------------------------------------------------------------------------
# epoch_general_gcn / evaluate_gcn
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_epoch_without_optimizer_is_eval_and_leaves_parameters_alone(small, kind):
    """Passing no optimizer means evaluation: model switches to eval mode, metrics are sane, weights unchanged."""
    np.random.seed(0)
    g = _graph(small, dense=(kind == "dense"))
    model = _build(kind, dropout=0.5)
    before = _snapshot(model)

    acc, loss = tg.epoch_general_gcn(g, model, "val")
    assert not model.training
    assert 0.0 <= acc <= 1.0 and np.isfinite(loss) and loss > 0
    for a, b in zip(before, _snapshot(model)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_epoch_with_optimizer_trains_and_updates_parameters(small, kind):
    """Passing an optimizer means a training step: model is in train mode and at least one parameter changes."""
    np.random.seed(0)
    g = _graph(small, dense=(kind == "dense"))
    model = _build(kind)
    opt = optim.Adam(model.parameters(), lr=0.05)
    before = _snapshot(model)

    tg.epoch_general_gcn(g, model, "train", opt)
    assert model.training
    assert any(not np.allclose(a, b) for a, b in zip(before, _snapshot(model)))


@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_training_decreases_train_loss(small, kind):
    """Smoke test that learning happens: loss after 20 Adam steps is lower than at the start."""
    np.random.seed(0)
    g = _graph(small, dense=(kind == "dense"))
    model = _build(kind)
    opt = optim.Adam(model.parameters(), lr=0.05)
    losses = [tg.epoch_general_gcn(g, model, "train", opt)[1] for _ in range(20)]
    assert losses[-1] < losses[0]


def test_evaluate_gcn_covers_all_splits_and_matches_epoch_eval(small):
    """evaluate_gcn returns (acc, loss) for train/val/test, agreeing with calling epoch_general_gcn per split."""
    np.random.seed(0)
    g = _graph(small, dense=False)
    model = _build("sparse", dropout=0.5)          # eval mode must switch dropout off
    metrics = tg.evaluate_gcn(model, g)
    assert set(metrics) == {"train", "val", "test"}
    for split, (acc, loss) in metrics.items():
        assert 0.0 <= acc <= 1.0 and np.isfinite(loss)
        ref_acc, ref_loss = tg.epoch_general_gcn(g, model, split)
        assert acc == pytest.approx(ref_acc)
        assert loss == pytest.approx(ref_loss, rel=1e-4)

@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_evaluate_gcn_track_mem(small, kind):
    """track_mem=True returns extra memory info without changing the metrics."""
    np.random.seed(0)
    g = _graph(small, dense=(kind == "dense"))
    model = _build(kind)
    plain = tg.evaluate_gcn(model, g)
    metrics, mem = tg.evaluate_gcn(model, g, track_mem=True)

    assert set(mem) == {"adj_MB", "rss_delta_MB"}
    for split in plain:                                     # same metrics with or without tracking
        assert metrics[split] == pytest.approx(plain[split])
    # adjacency size: N*N float32 entries for dense, the CSR arrays' byte count for sparse
    expected_bytes = SN * SN * 4 if kind == "dense" else g.adj.nbytes
    assert mem["adj_MB"] == pytest.approx(expected_bytes / 2**20)
    # rss_delta_MB is noisy (and nan without psutil), so only check it's a float
    assert isinstance(mem["rss_delta_MB"], float)


def test_adj_nbytes_sparse_is_smaller_than_dense(small):
    """adj_nbytes reports CSR bytes for sparse and N*N*4 for dense, and sparse wins on this sparse graph."""
    sparse, dense = _graph(small, False), _graph(small, True)
    assert tg.adj_nbytes(sparse.adj) == sparse.adj.nbytes
    assert tg.adj_nbytes(dense.adj) == SN * SN * 4
    assert tg.adj_nbytes(sparse.adj) < tg.adj_nbytes(dense.adj)


def test_rss_mb_is_a_number():
    """Process memory reading is a positive float, or nan if psutil isn't installed."""
    v = tg.rss_mb()
    assert isinstance(v, float) and (v > 0 or np.isnan(v))   # nan when psutil is missing

# ----------------------------------------------------------------------------
# train_gcn
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_train_gcn_learns_planted_partition_graph(small, kind):
    """End-to-end on the synthetic graph (not Cora): the loop must reach >80% accuracy and return a complete summary dict."""
    np.random.seed(0)
    g = _graph(small, dense=(kind == "dense"))
    model = _build(kind, hidden=16)
    best = tg.train_gcn(model, g, n_epochs=100, lr=0.05, weight_decay=0.0, log_every=1000)

    # the summary describes the best-validation epoch plus timing information
    assert set(best) == {"epoch", "val_loss", "val_acc", "test_acc",
                        "mean_step_ms", "train_s", "total_s"}
    assert 1 <= best["epoch"] <= 100
    assert best["mean_step_ms"] > 0
    assert best["test_acc"] > 0.8
    assert tg.evaluate_gcn(model, g)["train"][0] > 0.8   # [0] is accuracy

def test_train_gcn_timing_fields_are_consistent(small):
    """Timing bookkeeping: train time <= total time, and mean step time = train time / epochs."""
    np.random.seed(0)
    g = _graph(small, dense=False)
    model = _build("sparse")
    n_epochs = 10
    best = tg.train_gcn(model, g, n_epochs=n_epochs, lr=0.05, weight_decay=0.0, log_every=1000)

    assert 0 < best["train_s"] <= best["total_s"]          # total also includes the per-epoch eval
    # no early stopping, so every epoch ran: mean step = train_s / n_epochs
    assert best["mean_step_ms"] == pytest.approx(1000 * best["train_s"] / n_epochs, rel=1e-6)

def test_train_gcn_early_stops_when_validation_loss_stalls(small, capsys):
    """Early stopping triggers after `patience` epochs without a val-loss improvement."""
    np.random.seed(0)
    g = _graph(small, dense=False)
    model = _build("sparse")
    # lr = 0: parameters never move, so val loss never improves after epoch 1
    tg.train_gcn(model, g, n_epochs=50, lr=0.0, weight_decay=0.0, patience=1, log_every=1000)
    # epoch 1 sets the best loss; epoch 2 fails to improve; patience=1 -> stop at epoch 2
    assert "early stop at epoch 2" in capsys.readouterr().out


def test_dense_and_sparse_training_stay_in_sync(small):
    """Over 5 Adam steps (with weight decay) the sparse and dense models keep matching losses and weights."""
    sp, de = _model_pair()
    g_sp, g_de = _graph(small, False), _graph(small, True)
    opt_sp = optim.Adam(sp.parameters(), lr=0.01, weight_decay=5e-4)
    opt_de = optim.Adam(de.parameters(), lr=0.01, weight_decay=5e-4)

    for _ in range(5):
        l_sp = tg.epoch_general_gcn(g_sp, sp, "train", opt_sp)[1]
        l_de = tg.epoch_general_gcn(g_de, de, "train", opt_de)[1]
        assert l_sp == pytest.approx(l_de, rel=PRTOL)
    for a, b in zip(sp.parameters(), de.parameters()):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=PRTOL, atol=PATOL)


# ----------------------------------------------------------------------------
# build_dataset (CLI helper)
# ----------------------------------------------------------------------------
def test_build_dataset_synthetic():
    """--dataset synthetic builds a SyntheticGraphDataset of size n."""
    args = argparse.Namespace(dataset="synthetic", n=50, avg_degree=4, seed=0)
    ds = tg.build_dataset(args)
    assert isinstance(ds, datasets.SyntheticGraphDataset) and len(ds) == 50

def test_build_dataset_arxiv_dispatches_without_loading_data(monkeypatch):
    """--dataset arxiv constructs ArxivDataset; it is replaced by a stub so no real data is needed."""
    sentinel = object()
    monkeypatch.setattr(tg, "ArxivDataset", lambda: sentinel)
    args = argparse.Namespace(dataset="arxiv", n=1, avg_degree=1, seed=0)
    assert tg.build_dataset(args) is sentinel

def test_pick_device_cpu_and_invalid():
    """'cpu' resolves to the CPU device; an unknown device name is rejected."""
    assert tg.pick_device("cpu").name == "cpu"
    with pytest.raises(ValueError):
        tg.pick_device("tpu")

def test_pick_device_auto_matches_cuda_availability():
    """'auto' picks CUDA when available and CPU otherwise."""
    expected = "cuda" if ndl.cuda().enabled() else "cpu"
    assert tg.pick_device("auto").name == expected

@pytest.mark.skipif(ndl.cuda().enabled(), reason="CUDA is available")
def test_pick_device_cuda_raises_without_cuda():
    """Explicitly requesting CUDA on a machine without it is an error (only runs on CPU-only machines)."""
    with pytest.raises(RuntimeError):
        tg.pick_device("cuda")

def test_build_dataset_unknown_raises():
    """An unrecognized dataset name raises ValueError instead of silently falling back."""
    with pytest.raises(ValueError):
        tg.build_dataset(argparse.Namespace(dataset="nope", n=1, avg_degree=1, seed=0))
