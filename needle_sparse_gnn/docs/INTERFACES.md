# Interfaces

This is a general doc where we can define/standardize the functions we'll be using. Feel free to change the ones not implemented. 

All arrays are float32 values, int32 indices.

## CSRMatrix (csr.py)
- fields: `values (nnz,)`, `col_idx (nnz,)`, `row_ptr (n_rows+1,)`, `shape (R, C)`
- `CSRMatrix.from_dense(A)`, `.from_coo(rows, cols, vals, shape)`, `.to_dense()`
- `.transpose() -> CSRMatrix`
- `.nbytes`, `.nnz`

## Kernels (kernels.py)
- `spmm(S: CSRMatrix, D: ndarray[C, F]) -> ndarray[R, F]`
- `spmm_transpose(S, G: ndarray[R, F]) -> ndarray[C, F]`    # S^T @ G
- `sddmm(pattern: CSRMatrix, A: ndarray[R, F], B: ndarray[C, F]) -> values (nnz,)`
   values[e] = dot(A[row(e)], B[col(e)])   for each stored edge e

## Autodiff ops (ops.py)
- `sparse_matmul(S, D)`: grad wrt D = spmm_transpose(S, out_grad); S is constant.
- `sddmm_op(pattern, A, B)`: grad wrt A = spmm(S_g, B); grad wrt B = spmm_transpose(S_g, A)
   where S_g holds out_grad as the sparse values on the same pattern.
- `edge_softmax(pattern, scores)`: softmax over each row's edges.

## Layers (layers.py)
- `GCNLayer(in_dim, out_dim)`: forward(adj_norm: CSRMatrix, H) = adj_norm @ (H W) + b
- `DenseGCNLayer(in_dim, out_dim)`: forward(adj_norm: Tensor, H) = adj_norm @ (H W) + b
<!-- - `GATLayer(in_dim, out_dim)`: attention via sddmm + edge_softmax  -->

## Datasets (datasets.py)
Build a dataset object directly; there is no `load_graph` / `synthetic_graph` anymore.
- `GraphDataset` (base class, needle `Dataset`): full-batch node-classification graph
   - attributes: `adj` (CSRMatrix, D^-1/2 (A + I) D^-1/2, shape (N, N)), `X` (N, F), `y` (N,) int64,
     `train_mask`, `val_mask`, `test_mask` (bool, (N,)), `classes`
   - `.n_classes`
   - `.adj_dense(max_gb=8.0) -> ndarray (N, N)`: dense float32 copy of `adj`; allocates N*N*4 bytes.
     Raises `MemoryError` (with the required size) instead of allocating if that exceeds `max_gb`
   - `ds[i] -> (X[i], y[i])`, `len(ds) = N`
- `CoraDataset(seed, train_per_class, n_val, n_test)`: reads the raw LINQS files
  `cora.content` / `cora.cites` from `<repo>/data/cora` (path is hard-coded); random per-class split
- `ArxivDataset(path=None)`: ogbn-arxiv (N=169,343, F=128, 40 classes, ~1.17M directed edges), read
  directly from the **pre-downloaded** OGB folder `<repo>/data/ogbn_arxiv` (no `ogb` / torch needed)
   - files read: `raw/{edge,node-feat,node-label}` and `split/time/{train,valid,test}` (`.csv.gz` or `.csv`)
   - fixed OGB time-based split (train <= 2017, val 2018, test >= 2019); no seed / split-size args
   - features are dense and can be negative: use `prepare_graph(..., row_norm=False)`
   - the dense adjacency would be ~107 GiB, so the dense model is expected to be skipped

## Models (models.py)
- `GCN(in_dim, hidden_dim, out_dim, dropout, bias)`: sparse two-layer GCN.
   `forward(adj_norm: CSRMatrix, X) -> logits (N, out_dim)`,
   `predict_log_proba(adj_norm, X) -> log-softmax of the logits`
- `DenseGCN(...)`: same parameters, but `adj_norm` is a dense (N, N) `Tensor` (correctness / speed baseline)

## Training (train_gcn.py)
- `pick_device(name="auto") -> device`: `"auto"` = CUDA if needle's CUDA backend is available, else CPU;
   `"cpu"` / `"cuda"` force one (`"cuda"` raises if unavailable)
- `prepare_graph(ds, dense, device, row_norm=True) -> GraphData` (adjacency as CSR or dense Tensor,
   features, masked-loss targets)
- `epoch_general_gcn(g, model, split="train", opt=None) -> (acc, loss)`: one full-batch step; trains if `opt` is given
- `train_gcn(model, g, n_epochs, optimizer, lr, weight_decay, patience, log_every) -> dict`: metrics at the
   best-val-loss epoch: `epoch`, `val_loss`, `val_acc`, `test_acc`, plus timing:
   `mean_step_ms` (mean optimizer step), `train_s` (sum of steps), `total_s` (whole loop, includes the per-epoch eval)
- `evaluate_gcn(model, g, track_mem=False) -> {"train" | "val" | "test": (acc, loss)}`
   - with `track_mem=True` returns `(metrics, mem)`, `mem = {adj_MB, rss_delta_MB}`
   - `adj_MB` is exact (CSR `nbytes`, or N*N*4 for dense); `rss_delta_MB` is host RSS growth over one eval
     pass and is noisy (often ~0, and blind to GPU memory), so use `adj_MB` for the space comparison
   - needs `psutil` for RSS; without it `rss_delta_MB` is `nan`
- helpers: `rss_mb()`, `adj_nbytes(adj)`
- CLI: `python -m apps.train_gcn --dataset {cora,synthetic,arxiv} --model {dense,sparse,both}`
   - `--device {auto,cpu,cuda}`; a dense run that would exceed the `adj_dense` limit is skipped with a message
   - e.g. `python -m apps.train_gcn --dataset arxiv --model sparse --hidden 256 --wd 0`