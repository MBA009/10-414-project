// sparse_backend_cuda.cu -- CUDA sparse kernels.   [NAIVE + LOAD-BALANCED IMPLEMENTED]
//
// Same three operations as the CPU backend (sparse_backend_cpu.cc):
//   SpMM:          out = S @ D
//   SpMMTranspose: out = S^T @ G
//   SDDMM:         out[e] = dot(A[row(e)], B[col(e)])
// plus the per-row edge operations GAT needs on the GPU (edge softmax, row sum, row broadcast).
//
//   Version 1 (naive): one thread per row of the sparse matrix. A thread walks its row's
//       edges and loops over all F features itself. Simple, but a row with many edges
//       keeps its whole warp busy while the other 31 rows finish early, neighbouring
//       threads touch different rows of D (uncoalesced loads), the output is updated in
//       global memory once per edge, and S^T @ G scatters with atomicAdd.
//   Version 2 (load_balanced):
//       SpMM:  one warp per row. The warp loads 32 (col, value) pairs of its row at once
//              and broadcasts them with __shfl_sync; the 32 lanes split the F features, so
//              reads of D[j, :] are contiguous (coalesced) and each lane keeps its sum in a
//              register and writes the output once. A high-degree row now costs one warp,
//              not one thread holding up 31 others.
//       SpMM^T: the SpMM kernel run on the transposed pattern (cached on the CSRMatrix),
//              reading S's values through the permutation perm: no atomics.
//       SDDMM: one warp per EDGE: every warp does exactly F multiply-adds whatever the
//              degrees, so it is balanced even on skewed graphs; lanes split F and the dot
//              product is finished with a warp shuffle reduction.
//       Remaining limit: one extremely long row (a hub with 10^5 edges) still sits on a
//       single warp in SpMM; splitting such rows across warps is future work.
//   Analysis goal: explain the speedup across graphs with uniform vs skewed degrees.
//
// Two interfaces:
//   Host API   (spmm, spmm_transpose, sddmm): take numpy arrays, copy them to the GPU,
//              launch, copy the result back. Simple, but transfers dominate the time.
//   Device API (DeviceCSR + *_device): the sparse matrix is uploaded once into a
//              DeviceCSR (cached on the CSRMatrix by kernels.py), and the dense operands
//              are raw device pointers taken from needle's CUDA NDArrays. No host<->device
//              copies or sparse-matrix allocations per call; used by ops.py in training.
#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace needle {
namespace sparse {

namespace py = pybind11;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IndexArray = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;

#define BASE_THREAD_NUM 256  // threads per block; a multiple of WARP
#define WARP 32
#define FULL_MASK 0xffffffffu

#define CUDA_CHECK(call)                                                          \
  do {                                                                            \
    cudaError_t err_ = (call);                                                    \
    if (err_ != cudaSuccess) {                                                    \
      std::ostringstream msg_;                                                    \
      msg_ << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "             \
           << cudaGetErrorString(err_);                                           \
      throw std::runtime_error(msg_.str());                                       \
    }                                                                             \
  } while (0)

// ----------------------------------------------------------------------
// Device buffer: owns a cudaMalloc'd array, freed on scope exit (also on exceptions)
// ----------------------------------------------------------------------
template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;
  size_t size;
  explicit DeviceBuffer(size_t n) : size(n) {
    if (size > 0) CUDA_CHECK(cudaMalloc(&ptr, size * sizeof(T)));
  }
  DeviceBuffer(const T* host, size_t n) : DeviceBuffer(n) {
    if (size > 0) CUDA_CHECK(cudaMemcpy(ptr, host, size * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DeviceBuffer() { cudaFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Zero() {
    if (size > 0) CUDA_CHECK(cudaMemset(ptr, 0, size * sizeof(T)));
  }
  void CopyTo(T* host) const {
    if (size > 0) CUDA_CHECK(cudaMemcpy(host, ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

struct CudaDims {
  dim3 block, grid;
};

CudaDims OneThreadPer(size_t n) {
  /** 1D launch with one thread per item (a sparse row or an edge). */
  CudaDims dim;
  size_t num_blocks = (n + BASE_THREAD_NUM - 1) / BASE_THREAD_NUM;
  dim.block = dim3(BASE_THREAD_NUM, 1, 1);
  dim.grid = dim3(num_blocks > 0 ? num_blocks : 1, 1, 1);
  return dim;
}

CudaDims OneWarpPer(size_t n) {
  /** 1D launch with one 32-thread warp per item; BASE_THREAD_NUM / WARP items per block. */
  return OneThreadPer(n * WARP);
}

__device__ __forceinline__ size_t GlobalWarp() {
  // blockDim.x is a multiple of WARP, so all lanes of a warp agree on this value
  return (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
}

__device__ __forceinline__ float WarpSum(float x) {
  for (int offset = WARP / 2; offset > 0; offset /= 2) x += __shfl_xor_sync(FULL_MASK, x, offset);
  return x;  // every lane holds the total
}

__device__ __forceinline__ float WarpMax(float x) {
  for (int offset = WARP / 2; offset > 0; offset /= 2)
    x = fmaxf(x, __shfl_xor_sync(FULL_MASK, x, offset));
  return x;
}

// ----------------------------------------------------------------------
// Version 1 kernels: one thread per sparse row
// ----------------------------------------------------------------------
__global__ void SpmmNaiveKernel(const int32_t* row_ptr, const int32_t* col_idx,
                                const float* values, const float* D, float* out,
                                size_t n_rows, size_t F) {
  /** Thread i computes out[i, :] += sum over edges (i, j, v) of v * D[j, :] (out zeroed). */
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_rows) return;
  float* out_row = out + i * F;
  for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; e++) {
    const float v = values[e];
    const float* d_row = D + static_cast<size_t>(col_idx[e]) * F;
    for (size_t f = 0; f < F; f++) out_row[f] += v * d_row[f];
  }
}

__global__ void SpmmTransposeNaiveKernel(const int32_t* row_ptr, const int32_t* col_idx,
                                         const float* values, const float* G, float* out,
                                         size_t n_rows, size_t F) {
  /**
   * Thread i scatters row i of S: edge (i, j, v) adds v * G[i, :] into out[j, :] (out zeroed).
   * Several rows can share a column j, so the adds must be atomic.
   */
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_rows) return;
  const float* g_row = G + i * F;
  for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; e++) {
    const float v = values[e];
    float* out_row = out + static_cast<size_t>(col_idx[e]) * F;
    for (size_t f = 0; f < F; f++) atomicAdd(&out_row[f], v * g_row[f]);
  }
}

__global__ void SddmmNaiveKernel(const int32_t* row_ptr, const int32_t* col_idx,
                                 const float* A, const float* B, float* out, size_t n_rows,
                                 size_t F) {
  /** Thread i computes out[e] = dot(A[i, :], B[j, :]) for every edge e = (i, j) of row i. */
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_rows) return;
  const float* a_row = A + i * F;
  for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; e++) {
    const float* b_row = B + static_cast<size_t>(col_idx[e]) * F;
    float acc = 0.0f;
    for (size_t f = 0; f < F; f++) acc += a_row[f] * b_row[f];
    out[e] = acc;
  }
}

// ----------------------------------------------------------------------
// Version 2 kernels: warp-cooperative
// ----------------------------------------------------------------------
__global__ void SpmmWarpKernel(const int32_t* row_ptr, const int32_t* col_idx,
                               const float* values, const int32_t* perm, const float* D,
                               float* out, size_t n_rows, size_t F) {
  /**
   * Warp w computes out[w, :] = sum over edges (w, j, v) of v * D[j, :]; writes every
   * output entry exactly once (out need not be zeroed).
   *
   * The value of edge e is values[perm[e]] when perm is given (the S^T case: the pattern
   * is S^T's but the values are stored in S's order), else values[e].
   */
  const size_t row = GlobalWarp();
  const int lane = threadIdx.x % WARP;
  if (row >= n_rows) return;  // whole warp leaves together, so the shuffles below are safe
  const int32_t start = row_ptr[row], end = row_ptr[row + 1];

  for (size_t f0 = 0; f0 < F; f0 += WARP) {  // 32 features per pass, one per lane
    const size_t f = f0 + lane;
    float acc = 0.0f;
    for (int32_t base = start; base < end; base += WARP) {
      // each lane loads one edge of the next chunk of 32 (one coalesced read) ...
      const int32_t e = base + lane;
      int32_t my_col = 0;
      float my_val = 0.0f;
      if (e < end) {
        my_col = col_idx[e];
        my_val = values[perm ? perm[e] : e];
      }
      // ... and the warp walks those edges together, broadcasting each one to all lanes
      const int n = min(WARP, end - base);
      for (int k = 0; k < n; k++) {
        const int32_t c = __shfl_sync(FULL_MASK, my_col, k);
        const float v = __shfl_sync(FULL_MASK, my_val, k);
        if (f < F) acc += v * D[static_cast<size_t>(c) * F + f];  // lanes read D[c, f0:f0+32]
      }
    }
    if (f < F) out[row * F + f] = acc;
  }
}

__global__ void SddmmWarpKernel(const int32_t* row_idx, const int32_t* col_idx, const float* A,
                                const float* B, float* out, size_t nnz, size_t F) {
  /** Warp e computes out[e] = dot(A[row(e), :], B[col(e), :]): one warp per edge. */
  const size_t e = GlobalWarp();
  const int lane = threadIdx.x % WARP;
  if (e >= nnz) return;
  const float* a_row = A + static_cast<size_t>(row_idx[e]) * F;
  const float* b_row = B + static_cast<size_t>(col_idx[e]) * F;
  float acc = 0.0f;
  for (size_t f = lane; f < F; f += WARP) acc += a_row[f] * b_row[f];
  acc = WarpSum(acc);
  if (lane == 0) out[e] = acc;
}

// ----------------------------------------------------------------------
// Edge kernels (device API only): per-row operations over a row's stored entries
// ----------------------------------------------------------------------
__global__ void EdgeSoftmaxKernel(const int32_t* row_ptr, const float* scores, float* out,
                                  size_t n_rows) {
  /** Warp w: out[e] = exp(s[e] - max) / sum over row w of exp(s - max). */
  const size_t row = GlobalWarp();
  const int lane = threadIdx.x % WARP;
  if (row >= n_rows) return;
  const int32_t start = row_ptr[row], end = row_ptr[row + 1];
  float m = -INFINITY;
  for (int32_t e = start + lane; e < end; e += WARP) m = fmaxf(m, scores[e]);
  m = WarpMax(m);
  float sum = 0.0f;
  for (int32_t e = start + lane; e < end; e += WARP) sum += expf(scores[e] - m);
  sum = WarpSum(sum);
  for (int32_t e = start + lane; e < end; e += WARP) out[e] = expf(scores[e] - m) / sum;
}

__global__ void EdgeRowSumKernel(const int32_t* row_ptr, const float* values, float* out,
                                 size_t n_rows) {
  /** Warp w: out[w] = sum of the values stored in row w (0 for an empty row). */
  const size_t row = GlobalWarp();
  const int lane = threadIdx.x % WARP;
  if (row >= n_rows) return;
  float sum = 0.0f;
  for (int32_t e = row_ptr[row] + lane; e < row_ptr[row + 1]; e += WARP) sum += values[e];
  sum = WarpSum(sum);
  if (lane == 0) out[row] = sum;
}

__global__ void EdgeRowBroadcastKernel(const int32_t* row_idx, const float* x, float* out,
                                       size_t nnz) {
  /** Thread e: out[e] = x[row(e)]. */
  size_t e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < nnz) out[e] = x[row_idx[e]];
}

// ----------------------------------------------------------------------
// Launchers on device pointers, shared by the host and device APIs
// ----------------------------------------------------------------------
static void CheckLaunch() { CUDA_CHECK(cudaGetLastError()); }  // bad launch configuration

void LaunchSpmm(bool balanced, const int32_t* row_ptr, const int32_t* col_idx,
                const float* values, const int32_t* perm, const float* D, float* out,
                size_t n_rows, size_t F) {
  if (balanced) {
    CudaDims dim = OneWarpPer(n_rows);
    SpmmWarpKernel<<<dim.grid, dim.block>>>(row_ptr, col_idx, values, perm, D, out, n_rows, F);
  } else {
    if (perm != nullptr) throw std::invalid_argument("naive SpMM does not take perm");
    CUDA_CHECK(cudaMemset(out, 0, n_rows * F * sizeof(float)));
    CudaDims dim = OneThreadPer(n_rows);
    SpmmNaiveKernel<<<dim.grid, dim.block>>>(row_ptr, col_idx, values, D, out, n_rows, F);
  }
  CheckLaunch();
}

void LaunchSpmmTransposeNaive(const int32_t* row_ptr, const int32_t* col_idx,
                              const float* values, const float* G, float* out, size_t n_rows,
                              size_t n_cols, size_t F) {
  CUDA_CHECK(cudaMemset(out, 0, n_cols * F * sizeof(float)));
  CudaDims dim = OneThreadPer(n_rows);
  SpmmTransposeNaiveKernel<<<dim.grid, dim.block>>>(row_ptr, col_idx, values, G, out, n_rows, F);
  CheckLaunch();
}

void LaunchSddmm(bool balanced, const int32_t* row_ptr, const int32_t* row_idx,
                 const int32_t* col_idx, const float* A, const float* B, float* out,
                 size_t n_rows, size_t nnz, size_t F) {
  if (balanced) {
    CudaDims dim = OneWarpPer(nnz);
    SddmmWarpKernel<<<dim.grid, dim.block>>>(row_idx, col_idx, A, B, out, nnz, F);
  } else {
    CudaDims dim = OneThreadPer(n_rows);
    SddmmNaiveKernel<<<dim.grid, dim.block>>>(row_ptr, col_idx, A, B, out, n_rows, F);
  }
  CheckLaunch();
}

// ----------------------------------------------------------------------
// Host API: numpy in, numpy out (copies every call)
// ----------------------------------------------------------------------
static void CheckCSR(const IndexArray& row_ptr, const IndexArray& col_idx, size_t n_rows) {
  if (row_ptr.ndim() != 1 || static_cast<size_t>(row_ptr.shape(0)) != n_rows + 1)
    throw std::invalid_argument("row_ptr must have n_rows + 1 entries");
  if (col_idx.ndim() != 1 || col_idx.shape(0) != row_ptr.data()[n_rows])
    throw std::invalid_argument("col_idx must have row_ptr[-1] (= nnz) entries");
}

static std::vector<int32_t> RowIndices(const int32_t* row_ptr, size_t n_rows) {
  /** Expand row_ptr into the row of every stored entry (the COO view). */
  std::vector<int32_t> rows(row_ptr[n_rows]);
  for (size_t i = 0; i < n_rows; i++)
    for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; e++) rows[e] = static_cast<int32_t>(i);
  return rows;
}

FloatArray Spmm(IndexArray row_ptr, IndexArray col_idx, FloatArray values, FloatArray D,
                bool balanced) {
  if (D.ndim() != 2) throw std::invalid_argument("D must be 2D");
  size_t n_rows = row_ptr.shape(0) - 1, F = D.shape(1), nnz = col_idx.shape(0);
  CheckCSR(row_ptr, col_idx, n_rows);

  DeviceBuffer<int32_t> d_row_ptr(row_ptr.data(), n_rows + 1), d_col_idx(col_idx.data(), nnz);
  DeviceBuffer<float> d_values(values.data(), nnz), d_D(D.data(), D.size());
  DeviceBuffer<float> d_out(n_rows * F);

  LaunchSpmm(balanced, d_row_ptr.ptr, d_col_idx.ptr, d_values.ptr, nullptr, d_D.ptr, d_out.ptr,
             n_rows, F);

  FloatArray out({n_rows, F});
  d_out.CopyTo(out.mutable_data());
  return out;
}

FloatArray SpmmTranspose(IndexArray row_ptr, IndexArray col_idx, FloatArray values,
                         FloatArray G, size_t n_cols) {
  /**
   * Naive S^T @ G (atomic scatter). The balanced version is Spmm(balanced=true) on the
   * transposed pattern; kernels.py calls it that way.
   */
  if (G.ndim() != 2) throw std::invalid_argument("G must be 2D");
  size_t n_rows = row_ptr.shape(0) - 1, F = G.shape(1), nnz = col_idx.shape(0);
  CheckCSR(row_ptr, col_idx, n_rows);
  if (static_cast<size_t>(G.shape(0)) != n_rows)
    throw std::invalid_argument("G must have one row per row of S");

  DeviceBuffer<int32_t> d_row_ptr(row_ptr.data(), n_rows + 1), d_col_idx(col_idx.data(), nnz);
  DeviceBuffer<float> d_values(values.data(), nnz), d_G(G.data(), G.size());
  DeviceBuffer<float> d_out(n_cols * F);

  LaunchSpmmTransposeNaive(d_row_ptr.ptr, d_col_idx.ptr, d_values.ptr, d_G.ptr, d_out.ptr,
                           n_rows, n_cols, F);

  FloatArray out({n_cols, F});
  d_out.CopyTo(out.mutable_data());
  return out;
}

FloatArray Sddmm(IndexArray row_ptr, IndexArray col_idx, FloatArray A, FloatArray B,
                 bool balanced) {
  if (A.ndim() != 2 || B.ndim() != 2 || A.shape(1) != B.shape(1))
    throw std::invalid_argument("A and B must be 2D with the same number of columns");
  size_t n_rows = row_ptr.shape(0) - 1, F = A.shape(1), nnz = col_idx.shape(0);
  CheckCSR(row_ptr, col_idx, n_rows);

  DeviceBuffer<int32_t> d_row_ptr(row_ptr.data(), n_rows + 1), d_col_idx(col_idx.data(), nnz);
  std::vector<int32_t> rows = balanced ? RowIndices(row_ptr.data(), n_rows)
                                       : std::vector<int32_t>();
  DeviceBuffer<int32_t> d_row_idx(rows.data(), rows.size());
  DeviceBuffer<float> d_A(A.data(), A.size()), d_B(B.data(), B.size());
  DeviceBuffer<float> d_out(nnz);

  LaunchSddmm(balanced, d_row_ptr.ptr, d_row_idx.ptr, d_col_idx.ptr, d_A.ptr, d_B.ptr,
              d_out.ptr, n_rows, nnz, F);

  FloatArray out(nnz);
  d_out.CopyTo(out.mutable_data());
  return out;
}

// ----------------------------------------------------------------------
// Device API: the sparse matrix lives on the GPU, dense operands are device pointers
// ----------------------------------------------------------------------
class DeviceCSR {
  /**
   * A CSR matrix S (R x C) uploaded to the GPU once, together with what the balanced
   * kernels need: the row of every entry (for warp-per-edge SDDMM and row broadcast) and
   * the transposed pattern with its permutation (for atomic-free S^T @ G). Built by
   * kernels.py from CSRMatrix.transpose_structure() and cached on the CSRMatrix.
   */
 public:
  DeviceCSR(IndexArray row_ptr, IndexArray col_idx, FloatArray values, IndexArray t_row_ptr,
            IndexArray t_col_idx, IndexArray perm, size_t n_cols)
      : n_rows(row_ptr.shape(0) - 1),
        n_cols(n_cols),
        nnz(CheckedNnz(row_ptr, col_idx, values, t_row_ptr, t_col_idx, perm, n_cols)),
        row_ptr_(row_ptr.data(), n_rows + 1),
        col_idx_(col_idx.data(), nnz),
        row_idx_(RowIndices(row_ptr.data(), n_rows).data(), nnz),
        values_(values.data(), nnz),
        t_row_ptr_(t_row_ptr.data(), n_cols + 1),
        t_col_idx_(t_col_idx.data(), nnz),
        perm_(perm.data(), nnz) {}

  size_t nbytes() const {
    return (row_ptr_.size + col_idx_.size + row_idx_.size + t_row_ptr_.size + t_col_idx_.size +
            perm_.size) * sizeof(int32_t) + values_.size * sizeof(float);
  }

  static size_t CheckedNnz(const IndexArray& row_ptr, const IndexArray& col_idx,
                           const FloatArray& values, const IndexArray& t_row_ptr,
                           const IndexArray& t_col_idx, const IndexArray& perm, size_t n_cols) {
    /** Validate every size before anything is uploaded; returns nnz. */
    CheckCSR(row_ptr, col_idx, row_ptr.shape(0) - 1);
    const py::ssize_t nnz = col_idx.shape(0);
    if (values.size() != nnz || t_col_idx.size() != nnz || perm.size() != nnz ||
        t_row_ptr.size() != static_cast<py::ssize_t>(n_cols + 1) ||
        t_row_ptr.data()[n_cols] != nnz)
      throw std::invalid_argument("DeviceCSR: inconsistent array sizes");
    return nnz;
  }

  // values given as a device pointer override the stored ones (0 = use stored values)
  const float* Values(size_t values_ptr) const {
    return values_ptr ? reinterpret_cast<const float*>(values_ptr) : values_.ptr;
  }

  const size_t n_rows, n_cols, nnz;  // declared before the buffers: initialized first
  DeviceBuffer<int32_t> row_ptr_, col_idx_, row_idx_;
  DeviceBuffer<float> values_;
  DeviceBuffer<int32_t> t_row_ptr_, t_col_idx_, perm_;
};

static const float* In(size_t ptr) { return reinterpret_cast<const float*>(ptr); }
static float* Out(size_t ptr) { return reinterpret_cast<float*>(ptr); }

// The *_device functions take device pointers as integers (needle: array._handle.ptr()).
// The caller (kernels.py) checks shapes and allocates out; buffers must be compact float32.
void SpmmDevice(const DeviceCSR& S, size_t D, size_t out, size_t F, bool balanced,
                size_t values_ptr) {
  /** out (R x F) = S @ D (C x F). */
  LaunchSpmm(balanced, S.row_ptr_.ptr, S.col_idx_.ptr, S.Values(values_ptr), nullptr, In(D),
             Out(out), S.n_rows, F);
}

void SpmmTransposeDevice(const DeviceCSR& S, size_t G, size_t out, size_t F, bool balanced,
                         size_t values_ptr) {
  /** out (C x F) = S^T @ G (R x F). Balanced: SpMM over the transposed pattern, no atomics. */
  if (balanced) {
    LaunchSpmm(true, S.t_row_ptr_.ptr, S.t_col_idx_.ptr, S.Values(values_ptr), S.perm_.ptr,
               In(G), Out(out), S.n_cols, F);
  } else {
    LaunchSpmmTransposeNaive(S.row_ptr_.ptr, S.col_idx_.ptr, S.Values(values_ptr), In(G),
                             Out(out), S.n_rows, S.n_cols, F);
  }
}

void SddmmDevice(const DeviceCSR& S, size_t A, size_t B, size_t out, size_t F, bool balanced) {
  /** out (nnz,) = dot(A[row e], B[col e]) for A (R x F), B (C x F). */
  LaunchSddmm(balanced, S.row_ptr_.ptr, S.row_idx_.ptr, S.col_idx_.ptr, In(A), In(B), Out(out),
              S.n_rows, S.nnz, F);
}

void EdgeSoftmaxDevice(const DeviceCSR& S, size_t scores, size_t out) {
  CudaDims dim = OneWarpPer(S.n_rows);
  EdgeSoftmaxKernel<<<dim.grid, dim.block>>>(S.row_ptr_.ptr, In(scores), Out(out), S.n_rows);
  CheckLaunch();
}

void EdgeRowSumDevice(const DeviceCSR& S, size_t values, size_t out) {
  CudaDims dim = OneWarpPer(S.n_rows);
  EdgeRowSumKernel<<<dim.grid, dim.block>>>(S.row_ptr_.ptr, In(values), Out(out), S.n_rows);
  CheckLaunch();
}

void EdgeRowBroadcastDevice(const DeviceCSR& S, size_t x, size_t out) {
  CudaDims dim = OneThreadPer(S.nnz);
  EdgeRowBroadcastKernel<<<dim.grid, dim.block>>>(S.row_idx_.ptr, In(x), Out(out), S.nnz);
  CheckLaunch();
}

void Synchronize() {
  /** Wait until every queued kernel has finished; rethrows errors raised while they ran. */
  CUDA_CHECK(cudaDeviceSynchronize());
}

int DeviceCount() {
  /** Number of visible GPUs; 0 (instead of an exception) when there is no driver/GPU. */
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();  // clear the sticky error
    return 0;
  }
  return n;
}

}  // namespace sparse
}  // namespace needle

PYBIND11_MODULE(sparse_backend_cuda, m) {
  namespace py = pybind11;
  using namespace needle::sparse;
  m.attr("__device_name__") = "cuda";

  m.def("device_count", DeviceCount);
  m.def("synchronize", Synchronize, "wait for all queued GPU work (the *_device calls are async)");

  // host API
  m.def("spmm", Spmm, "out = S @ D", py::arg("row_ptr"), py::arg("col_idx"),
        py::arg("values"), py::arg("D"), py::arg("balanced") = false);
  m.def("spmm_transpose", SpmmTranspose, "out = S^T @ G (naive, atomic scatter)",
        py::arg("row_ptr"), py::arg("col_idx"), py::arg("values"), py::arg("G"),
        py::arg("n_cols"));
  m.def("sddmm", Sddmm, "out[e] = dot(A[row(e)], B[col(e)])", py::arg("row_ptr"),
        py::arg("col_idx"), py::arg("A"), py::arg("B"), py::arg("balanced") = false);

  // device API
  py::class_<DeviceCSR>(m, "DeviceCSR")
      .def(py::init<IndexArray, IndexArray, FloatArray, IndexArray, IndexArray, IndexArray,
                    size_t>(),
           py::arg("row_ptr"), py::arg("col_idx"), py::arg("values"), py::arg("t_row_ptr"),
           py::arg("t_col_idx"), py::arg("perm"), py::arg("n_cols"))
      .def_readonly("n_rows", &DeviceCSR::n_rows)
      .def_readonly("n_cols", &DeviceCSR::n_cols)
      .def_readonly("nnz", &DeviceCSR::nnz)
      .def_property_readonly("nbytes", &DeviceCSR::nbytes);
  m.def("spmm_device", SpmmDevice, py::arg("S"), py::arg("D"), py::arg("out"), py::arg("F"),
        py::arg("balanced"), py::arg("values") = 0);
  m.def("spmm_transpose_device", SpmmTransposeDevice, py::arg("S"), py::arg("G"),
        py::arg("out"), py::arg("F"), py::arg("balanced"), py::arg("values") = 0);
  m.def("sddmm_device", SddmmDevice, py::arg("S"), py::arg("A"), py::arg("B"), py::arg("out"),
        py::arg("F"), py::arg("balanced"));
  m.def("edge_softmax_device", EdgeSoftmaxDevice, py::arg("S"), py::arg("scores"),
        py::arg("out"));
  m.def("edge_row_sum_device", EdgeRowSumDevice, py::arg("S"), py::arg("values"),
        py::arg("out"));
  m.def("edge_row_broadcast_device", EdgeRowBroadcastDevice, py::arg("S"), py::arg("x"),
        py::arg("out"));
}