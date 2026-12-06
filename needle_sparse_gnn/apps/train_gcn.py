"""
train_gcn.py -- train and evaluate a GCN (dense baseline and/or sparse) on a GraphDataset.

    python -m apps.train_gcn --dataset cora --model both          # from the repo root
    python -m apps.train_gcn --dataset synthetic --n 20000 --model sparse

Structure follows the other apps' training files:
    prepare_graph      GraphDataset -> needle Tensors (adjacency dense or CSR)
    epoch_general_gcn  one full-batch step (train if opt is given, else eval)
    train_gcn          n_epochs of training with model selection on val loss
    evaluate_gcn       accuracy / loss on every split from one eval-mode pass
"""

# This file contains "substantial AI-generated code"

import argparse
import sys
import time
from dataclasses import dataclass
import gc
import os

import numpy as np

try:
    import psutil
    _proc = psutil.Process(os.getpid())
except ImportError:
    _proc = None

sys.path.append("python/")

import needle as ndl
from needle import ops, optim
from needle.autograd import Tensor

try:                                    # python/needle is on sys.path (e.g. under pytest)
    from sparse.datasets import CoraDataset, SyntheticGraphDataset, ArxivDataset
except ModuleNotFoundError:              # `sparse` not on sys.path, only python/ is
    from needle.sparse.datasets import CoraDataset, SyntheticGraphDataset, ArxivDataset

from apps.models import GCN, DenseGCN

SPLITS = ("train", "val", "test")

# ----------------------------------------------------------------------------
# eval helpers
# ----------------------------------------------------------------------------

def rss_mb():
    return _proc.memory_info().rss / 2**20 if _proc else float("nan")


def adj_nbytes(adj):
    """Exact adjacency storage: CSRMatrix.nbytes, or N*N*4 for a dense float32 Tensor."""
    if hasattr(adj, "nbytes"):
        return adj.nbytes
    return int(np.prod(adj.shape)) * 4

# ----------------------------------------------------------------------------
# device
# ----------------------------------------------------------------------------
def pick_device(name="auto"):
    """"auto": CUDA if this runtime has it, else CPU. "cuda" / "cpu" force one."""
    if name not in ("auto", "cpu", "cuda"):
        raise ValueError(f"unknown device {name!r}; expected auto, cpu or cuda")
    if name != "cpu":
        cuda = ndl.cuda()
        if cuda.enabled():
            return cuda
        if name == "cuda":
            raise RuntimeError("--device cuda requested but needle's CUDA backend is not available")
    return ndl.cpu()


# ----------------------------------------------------------------------------
# data preparation
# ----------------------------------------------------------------------------
@dataclass
class GraphData:
    adj: object          # CSRMatrix (sparse) or Tensor (N, N) (dense)
    X: Tensor            # (N, F)
    y: np.ndarray        # (N,) int64
    masks: dict          # split -> bool (N,)
    targets: dict        # split -> (N, C) Tensor, 1/|split| at (i, y_i) for i in split
    n_classes: int


def row_normalize(X):
    """Row-normalize features so each row sums to 1 (as in Kipf & Welling)."""
    s = X.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return X / s


def make_targets(y, mask, n_classes, device):
    """Constant T so that  -sum(log_probs * T)  is the mean NLL over the masked nodes.
    Needle has no boolean indexing, so the mask is folded into the loss weights."""
    idx = np.where(mask)[0]
    T = np.zeros((y.shape[0], n_classes), dtype=np.float32)
    T[idx, y[idx]] = 1.0 / len(idx)
    return Tensor(T, device=device, dtype="float32", requires_grad=False)


def prepare_graph(ds, dense, device, row_norm=True):
    X = np.asarray(ds.X, dtype=np.float32)
    if row_norm:
        X = row_normalize(X)
    y = np.asarray(ds.y).astype(np.int64)
    masks = dict(zip(SPLITS, (ds.train_mask, ds.val_mask, ds.test_mask)))
    adj = (Tensor(ds.adj_dense(), device=device, dtype="float32", requires_grad=False)
           if dense else ds.adj)
    return GraphData(
        adj=adj,
        X=Tensor(X, device=device, dtype="float32", requires_grad=False),
        y=y,
        masks=masks,
        targets={s: make_targets(y, m, ds.n_classes, device) for s, m in masks.items()},
        n_classes=ds.n_classes,
    )


# ----------------------------------------------------------------------------
# loss / accuracy
# ----------------------------------------------------------------------------
def nll(log_probs, targets):
    return -ops.summation(ops.summation(log_probs * targets, axes=1))


def _accuracy(log_probs_np, y, mask):
    return float((log_probs_np.argmax(axis=1)[mask] == y[mask]).mean())


# ----------------------------------------------------------------------------
# training / evaluation
# ----------------------------------------------------------------------------
def epoch_general_gcn(g, model, split="train", opt=None):
    """One full-batch pass. If opt is not None: train mode, one parameter update on `split`.
    If opt is None: eval mode, no update. Returns (acc, loss) on `split`."""
    if opt is not None:
        model.train()
        opt.reset_grad()
    else:
        model.eval()
    log_probs = model.predict_log_proba(g.adj, g.X)
    loss = nll(log_probs, g.targets[split])
    if opt is not None:
        loss.backward()
        opt.step()
    acc = _accuracy(log_probs.numpy(), g.y, g.masks[split])
    return acc, loss.numpy().item()


def evaluate_gcn(model, g, track_mem=False):
    """Eval-mode forward once -> {split: (acc, loss)} for train/val/test.
    With track_mem=True returns (metrics, mem) where mem = {adj_MB, rss_delta_MB}."""
    if track_mem:
        gc.collect()
        rss0 = rss_mb()
    model.eval()
    log_probs = model.predict_log_proba(g.adj, g.X)
    lp = log_probs.numpy()
    metrics = {s: (_accuracy(lp, g.y, g.masks[s]), nll(log_probs, g.targets[s]).numpy().item())
               for s in SPLITS}
    if not track_mem:
        return metrics
    mem = dict(adj_MB=adj_nbytes(g.adj) / 2**20, rss_delta_MB=rss_mb() - rss0)
    return metrics, mem


def train_gcn(model, g, n_epochs=200, optimizer=optim.Adam, lr=0.01, weight_decay=5e-4,
              patience=0, log_every=10):
    """Trains for n_epochs; returns the metrics at the epoch with the lowest val loss
    (dict: epoch, val_loss, val_acc, test_acc, mean_step_ms)."""
    opt = optimizer(model.parameters(), lr=lr, weight_decay=weight_decay)
    best = dict(epoch=0, val_loss=float("inf"), val_acc=0.0, test_acc=0.0)
    bad, step_times = 0, []
    t_start = time.perf_counter() 

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        _, train_loss = epoch_general_gcn(g, model, "train", opt)
        step_times.append(time.time() - t0)

        m = evaluate_gcn(model, g)
        gc.collect()
        val_acc, val_loss = m["val"]
        if val_loss < best["val_loss"]:
            best = dict(epoch=epoch, val_loss=val_loss, val_acc=val_acc, test_acc=m["test"][0])
            bad = 0
        else:
            bad += 1

        if epoch == 1 or epoch % log_every == 0:
            print(f"epoch {epoch:4d}  loss {train_loss:.4f}  train {m['train'][0]:.3f}  "
                  f"val {val_acc:.3f} (loss {val_loss:.4f})  test {m['test'][0]:.3f}  "
                  f"{step_times[-1] * 1000:.1f} ms/step")
        if patience > 0 and bad >= patience:
            print(f"early stop at epoch {epoch}")
            break

    best["total_s"] = time.perf_counter() - t_start
    best["train_s"] = float(np.sum(step_times))
    best["mean_step_ms"] = 1000 * float(np.mean(step_times))
    return best


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_dataset(args):
    if args.dataset == "cora":
        return CoraDataset(seed=args.seed)
    if args.dataset == "arxiv":
        return ArxivDataset()
    if args.dataset == "synthetic":
        return SyntheticGraphDataset(args.n, avg_degree=args.avg_degree, seed=args.seed)
    raise ValueError(f"unknown dataset {args.dataset!r}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cora", choices=["cora", "synthetic", "arxiv"])
    p.add_argument("--n", type=int, default=10000, help="synthetic: number of nodes")
    p.add_argument("--avg-degree", type=int, default=8, help="synthetic")
    p.add_argument("--model", choices=["dense", "sparse", "both"], default="both")
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=0, help="0 disables early stopping")
    p.add_argument("--bias", action="store_true")
    p.add_argument("--no-row-norm", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    args = p.parse_args()

    device = pick_device(args.device)
    print(f"device: {device}")
    ds = build_dataset(args)
    print(f"{args.dataset}: N={len(ds)}, features={ds.X.shape[1]}, classes={ds.n_classes}, "
          f"nnz={ds.adj.nnz}, train/val/test="
          f"{ds.train_mask.sum()}/{ds.val_mask.sum()}/{ds.test_mask.sum()}")

    kinds = ["dense", "sparse"] if args.model == "both" else [args.model]
    results = {}
    for kind in kinds:
        print(f"\n=== {kind} GCN ===")
        np.random.seed(args.seed)                       # same init for both models
        try:
            g = prepare_graph(ds, dense=(kind == "dense"), device=device,
                              row_norm=(args.dataset == "cora" and not args.no_row_norm))
        except MemoryError as e:
            print(f"skipping dense: {e}")
            continue
        Model = DenseGCN if kind == "dense" else GCN
        model = Model(ds.X.shape[1], args.hidden, g.n_classes,
                      dropout=args.dropout, bias=args.bias, device=device)
        res = train_gcn(model, g, n_epochs=args.epochs, lr=args.lr, weight_decay=args.wd,
                        patience=args.patience, log_every=args.log_every)
        print(f"best epoch {res['epoch']}: val acc {res['val_acc']:.3f}, "
              f"test acc {res['test_acc']:.3f}  (mean train step {res['mean_step_ms']:.1f} ms)")
        results[kind] = res

    if len(results) == 2:
        d, s = results["dense"]["mean_step_ms"], results["sparse"]["mean_step_ms"]
        print(f"\nspeed: dense {d:.1f} ms/step vs sparse {s:.1f} ms/step ({d / s:.2f}x)")


if __name__ == "__main__":
    main()
