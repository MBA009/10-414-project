// sparse_backend_cpu.cc -- CPU sparse kernels in C++.   [NAIVE + LOAD-BALANCED IMPLEMENTED]
//
// All matrices are row-major float32; CSR indices are int32 (see docs/INTERFACES.md).
// The sparse matrix S (R x C) arrives as its three CSR arrays:
//   row_ptr (R+1,), col_idx (nnz,), values (nnz,)
//
//   SpMM:          for each row i, for each nonzero (j, v) in row i: out[i,:] += v * D[j,:]
//   SpMMTranspose: same loop, scattering into out[j,:] += v * G[i,:]  (S^T @ G without forming S^T)
//   SDDMM:         for each stored edge (i, j): out[e] = dot(A[i,:], B[j,:])
//
// Two versions:
//   naive         : serial, one pass over the rows, innermost loop over the F features
//                   (contiguous in memory, so the compiler can vectorize it).
//   load_balanced : the same loops run in parallel with OpenMP. Rows are split into one
//                   contiguous chunk per thread so that every chunk holds about the same
//                   work (edges + rows), not the same number of rows, so a few
//                   high-degree nodes cannot leave the other threads idle.
//                   Each thread owns whole output rows, so no locks or atomics are needed.
//                   S^T @ G is done as SpmmBalanced on the cached transposed pattern
//                   (see CSRMatrix.transpose_structure), which avoids the scatter.
// Without -fopenmp the pragmas are ignored and the balanced version runs serially.
//
// Built as the Python module sparse_backend_cpu (see CMakeLists.txt / Makefile) and
// called from python/needle/sparse/kernels.py.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace needle {
namespace sparse {

namespace py = pybind11;

// forcecast converts other dtypes; c_style guarantees a contiguous row-major buffer.
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IndexArray = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;

// ----------------------------------------------------------------------
// Kernels on raw pointers (kept free of pybind so they read like the math)
//   The row loops are plain functions over a row range [row_begin, row_end): the serial
//   kernels call them on all rows, the parallel ones on one chunk per task. Keeping them
//   out of the OpenMP region matters: there the compiler sees F and the pointers as
//   captured variables and stops vectorizing the feature loop.
// ----------------------------------------------------------------------
void SpmmRows(const int32_t* row_ptr, const int32_t* col_idx, const float* values,
              const float* D, float* out, size_t row_begin, size_t row_end, size_t F) {
  /**
   * out[i, :] = sum over edges (i, j, v) of v * D[j, :] for i in [row_begin, row_end).
   * Row i of the output is a weighted sum of the rows of D that row i points to.
   * Each output row is cleared first, so out need not be zero-initialized.
   */
  for (size_t i = row_begin; i < row_end; i++) {
    float* out_row = out + i * F;
    std::fill(out_row, out_row + F, 0.0f);
    for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; e++) {
      const float v = values[e];
      const float* d_row = D + static_cast<size_t>(col_idx[e]) * F;
      for (size_t f = 0; f < F; f++) out_row[f] += v * d_row[f];
    }
  }
}

void SddmmRows(const int32_t* row_ptr, const int32_t* col_idx, const float* A, const float* B,
               float* out, size_t row_begin, size_t row_end, size_t F) {
  /** out[e] = dot(A[i], B[j]) for every stored edge e = (i, j) of the rows in the range. */
  for (size_t i = row_begin; i < row_end; i++) {
    const float* a_row = A + i * F;
    for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; e++) {
      const float* b_row = B + static_cast<size_t>(col_idx[e]) * F;
      float acc = 0.0f;
      // a sum is a reduction: allow SIMD lanes to keep partial sums (reorders the adds)
#pragma omp simd reduction(+ : acc)
      for (size_t f = 0; f < F; f++) acc += a_row[f] * b_row[f];
      out[e] = acc;
    }
  }
}

void SpmmKernel(const int32_t* row_ptr, const int32_t* col_idx, const float* values,
                const float* D, float* out, size_t n_rows, size_t F) {
  /** out = S @ D, serial.  out has shape (n_rows, F). */
  SpmmRows(row_ptr, col_idx, values, D, out, 0, n_rows, F);
}

void SpmmTransposeKernel(const int32_t* row_ptr, const int32_t* col_idx, const float* values,
                         const float* G, float* out, size_t n_rows, size_t F) {
  /**
   * out = S^T @ G, serial.  out must be zero-initialized, shape (n_cols, F).
   * Walks S row by row like SpmmKernel but scatters: edge (i, j, v) adds v * G[i] to out[j].
   */
  for (size_t i = 0; i < n_rows; i++) {
    const float* g_row = G + i * F;
    for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; e++) {
      const float v = values[e];
      float* out_row = out + static_cast<size_t>(col_idx[e]) * F;
      for (size_t f = 0; f < F; f++) out_row[f] += v * g_row[f];
    }
  }
}

void SddmmKernel(const int32_t* row_ptr, const int32_t* col_idx, const float* A,
                 const float* B, float* out, size_t n_rows, size_t F) {
  /** out[e] = dot(A[i], B[j]) for every stored edge e = (i, j), serial.  out: (nnz,). */
  SddmmRows(row_ptr, col_idx, A, B, out, 0, n_rows, F);
}

// ----------------------------------------------------------------------
// Load-balanced kernels (OpenMP)
// ----------------------------------------------------------------------
static int NumThreads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

// Chunks per thread: more chunks than threads, handed out dynamically, so faster cores
// (e.g. performance vs efficiency cores) simply take more chunks.
#define CHUNKS_PER_THREAD 8

std::vector<size_t> BalancedRowSplits(const int32_t* row_ptr, size_t n_rows, size_t n_parts) {
  /**
   * Boundaries b[0]=0 <= b[1] <= ... <= b[n_parts]=n_rows so that every chunk of rows
   * [b[k], b[k+1]) has about the same work. The work before row i is row_ptr[i] + i
   * (edges, plus a unit per row for its fixed cost); it grows with i, so each boundary
   * is found by binary search.
   */
  std::vector<size_t> bounds(n_parts + 1, n_rows);
  bounds[0] = 0;
  const double total = static_cast<double>(row_ptr[n_rows]) + n_rows;
  for (size_t k = 1; k < n_parts; k++) {
    const double target = total * k / n_parts;
    size_t lo = bounds[k - 1], hi = n_rows;  // first row whose work-before reaches target
    while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (static_cast<double>(row_ptr[mid]) + mid < target) lo = mid + 1;
      else hi = mid;
    }
    bounds[k] = lo;
  }
  return bounds;
}

void SpmmBalancedKernel(const int32_t* row_ptr, const int32_t* col_idx, const float* values,
                        const float* D, float* out, size_t n_rows, size_t F) {
  /**
   * out = S @ D in parallel over work-balanced chunks of output rows. Every row belongs to
   * exactly one chunk, so threads never write the same memory: no locks or atomics.
   */
  const int n_chunks = NumThreads() * CHUNKS_PER_THREAD;
  const std::vector<size_t> b = BalancedRowSplits(row_ptr, n_rows, n_chunks);
#pragma omp parallel for schedule(dynamic, 1)
  for (int k = 0; k < n_chunks; k++) SpmmRows(row_ptr, col_idx, values, D, out, b[k], b[k + 1], F);
}

void SddmmBalancedKernel(const int32_t* row_ptr, const int32_t* col_idx, const float* A,
                         const float* B, float* out, size_t n_rows, size_t F) {
  /** SDDMM in parallel over work-balanced chunks of rows (each edge written once). */
  const int n_chunks = NumThreads() * CHUNKS_PER_THREAD;
  const std::vector<size_t> b = BalancedRowSplits(row_ptr, n_rows, n_chunks);
#pragma omp parallel for schedule(dynamic, 1)
  for (int k = 0; k < n_chunks; k++) SddmmRows(row_ptr, col_idx, A, B, out, b[k], b[k + 1], F);
}

// ----------------------------------------------------------------------
// numpy-facing wrappers: check shapes, allocate the output, call the kernel
// ----------------------------------------------------------------------
static void CheckCSR(const IndexArray& row_ptr, const IndexArray& col_idx, size_t n_rows) {
  if (row_ptr.ndim() != 1 || static_cast<size_t>(row_ptr.shape(0)) != n_rows + 1)
    throw std::invalid_argument("row_ptr must have n_rows + 1 entries");
  if (col_idx.ndim() != 1 || col_idx.shape(0) != row_ptr.data()[n_rows])
    throw std::invalid_argument("col_idx must have row_ptr[-1] (= nnz) entries");
}

FloatArray Spmm(IndexArray row_ptr, IndexArray col_idx, FloatArray values, FloatArray D,
                bool balanced) {
  if (D.ndim() != 2) throw std::invalid_argument("D must be 2D");
  size_t n_rows = row_ptr.shape(0) - 1, F = D.shape(1);
  CheckCSR(row_ptr, col_idx, n_rows);
  FloatArray out({n_rows, F});
  if (balanced) {
    SpmmBalancedKernel(row_ptr.data(), col_idx.data(), values.data(), D.data(),
                       out.mutable_data(), n_rows, F);
  } else {
    SpmmKernel(row_ptr.data(), col_idx.data(), values.data(), D.data(), out.mutable_data(),
               n_rows, F);
  }
  return out;
}

FloatArray SpmmTranspose(IndexArray row_ptr, IndexArray col_idx, FloatArray values,
                         FloatArray G, size_t n_cols) {
  if (G.ndim() != 2) throw std::invalid_argument("G must be 2D");
  size_t n_rows = row_ptr.shape(0) - 1, F = G.shape(1);
  CheckCSR(row_ptr, col_idx, n_rows);
  if (static_cast<size_t>(G.shape(0)) != n_rows)
    throw std::invalid_argument("G must have one row per row of S");
  FloatArray out({n_cols, F});
  std::fill(out.mutable_data(), out.mutable_data() + n_cols * F, 0.0f);
  SpmmTransposeKernel(row_ptr.data(), col_idx.data(), values.data(), G.data(),
                      out.mutable_data(), n_rows, F);
  return out;
}

FloatArray Sddmm(IndexArray row_ptr, IndexArray col_idx, FloatArray A, FloatArray B,
                 bool balanced) {
  if (A.ndim() != 2 || B.ndim() != 2 || A.shape(1) != B.shape(1))
    throw std::invalid_argument("A and B must be 2D with the same number of columns");
  size_t n_rows = row_ptr.shape(0) - 1, F = A.shape(1);
  CheckCSR(row_ptr, col_idx, n_rows);
  FloatArray out(col_idx.shape(0));
  auto kernel = balanced ? SddmmBalancedKernel : SddmmKernel;
  kernel(row_ptr.data(), col_idx.data(), A.data(), B.data(), out.mutable_data(), n_rows, F);
  return out;
}

}  // namespace sparse
}  // namespace needle

PYBIND11_MODULE(sparse_backend_cpu, m) {
  namespace py = pybind11;
  using namespace needle::sparse;
  m.attr("__device_name__") = "cpu";

  m.def("num_threads", NumThreads, "OpenMP threads used by the balanced kernels");
  m.def("spmm", Spmm, "out = S @ D", py::arg("row_ptr"), py::arg("col_idx"),
        py::arg("values"), py::arg("D"), py::arg("balanced") = false);
  m.def("spmm_transpose", SpmmTranspose, "out = S^T @ G", py::arg("row_ptr"),
        py::arg("col_idx"), py::arg("values"), py::arg("G"), py::arg("n_cols"));
  m.def("sddmm", Sddmm, "out[e] = dot(A[row(e)], B[col(e)])", py::arg("row_ptr"),
        py::arg("col_idx"), py::arg("A"), py::arg("B"), py::arg("balanced") = false);
}