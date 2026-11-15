// Matrix-multiplication kernels.
//
// All matrices are row-major. B ("weights") is stored [K, N] for the FP32 and
// basic INT8 kernels, which is the GPT-2 Conv1D layout. The optimised INT8
// kernels use a one-time repacked copy of B (see PackedB).
#pragma once

#include <cstdio>

#include "common.h"

namespace ffn {

// ---------------------------------------------------------------------------
// Tiling used by every parallel kernel: the output C[M, N] is cut into
// tm x tn tiles that OpenMP distributes with schedule(runtime) (so OMP_SCHEDULE
// can be varied without recompiling). Tiles span columns as well as rows so
// that M = 1 (single-token decode) still has parallelism.
struct Tiling {
  int tm = 1, tn = 1;
};
// Auto:  full-width row blocks while there are enough rows for every thread;
//        otherwise split the columns just enough that the tile count is a
//        multiple of the thread count (default; see decisions.md D-27).
// Rows:  row blocks only, one per thread, each spanning all N columns (a
//        kernel that never splits a row). At M = 1 it leaves every thread but
//        one idle. (Not the midterm's scheme -- that one is 2-D tiles; see
//        gemm_midterm and decisions.md D-27.)
// Tiles: fine 2-D (row block x column block) tiles, >= 4 per thread, column
//        tiles at most 512 wide.
enum class Decomp { Auto, Rows, Tiles };
extern Decomp g_decomp;  // set from the CLI (--decomp)
const char* decomp_name(Decomp d);
bool parse_decomp(const std::string& s, Decomp* d);
// row_align: tile heights (except the last) are multiples of this (kernel MR).
Tiling choose_tiling(int M, int N, int threads, int col_align, int row_align = 1);

// ---------------------------------------------------------------------------
// FP32:  C[M,N] = A[M,K] * B[K,N]
void gemm_f32_serial(const float* A, int lda, const float* B, float* C, int M, int K, int N);
void gemm_f32_parallel(const float* A, int lda, const float* B, float* C, int M, int K, int N);

// FP32 baseline adapted from the midterm's gemm_simd.c (src/gemm_midterm.cpp):
// tile^3 blocking, OpenMP over 2-D C tiles, 4x16 FMA micro-kernel.
// C = A*B when zero_c, else C += A*B. Always parallel (runs on the current
// OpenMP thread count; 1 thread = serial).
extern int g_midterm_tile;  // --tile (default 64, the midterm default)
const char* midterm_kernel_flavor();
void gemm_midterm(const float* A, int lda, const float* B, int ldb, float* C, int ldc, int M, int K, int N, int tile,
                  bool zero_c);

// ---------------------------------------------------------------------------
// Basic INT8:  C32[M,N] = A8[M,K] * B8[K,N], int32 accumulation.
// Same i-k-j loop as the FP32 kernels; only the element types differ.
void gemm_s8_serial(const int8_t* A, int lda, const int8_t* B, int32_t* C, int M, int K, int N);
void gemm_s8_parallel(const int8_t* A, int lda, const int8_t* B, int32_t* C, int M, int K, int N);

// ---------------------------------------------------------------------------
// Optimised INT8 kernels.
enum class Int8Kernel {
  Auto,        // best available on this build
  Scalar,      // portable packed dot-product kernel (compiler auto-vectorised)
  NeonDot,     // ARMv8.2 SDOT     (__ARM_FEATURE_DOTPROD)
  NeonI8mm,    // ARMv8.6 SMMLA    (__ARM_FEATURE_MATMUL_INT8)
  X86,         // first x86 kernel (D-12..D-14): 2x4 dot-product layout, |a|*sign(b,a), 256-bit; AVX2
               // maddubs, or vpdpbusd when compiled with VNNI. Kept for comparison (D-46).
  X86Avx2,     // 4x16 broadcast kernel, k-quad packed weights, |a|*sign(b,a) + maddubs/madd (D-46)
  X86Vnni256,  // 4x32 broadcast kernel, unsigned activations (a+128) x signed weights, 256-bit
               // EVEX vpdpbusd, compensation 128*colsum (AVX512-VNNI + VL; D-46)
  X86Vnni512,  // as X86Vnni256 with 512-bit registers, 4x64 (AVX512-VNNI + BW; D-46)
};
const char* kernel_name(Int8Kernel k);
bool kernel_available(Int8Kernel k);
Int8Kernel resolve_kernel(Int8Kernel k);  // Auto -> best available
bool parse_kernel(const std::string& s, Int8Kernel* out);
// Description of what the X86 kernel compiles to ("avx2", "avx-vnni", ...).
const char* x86_kernel_flavor();

// Weights repacked for a specific kernel:
//   Scalar / NeonDot / X86: B^T, i.e. [Np, Kp] -- each output column's weights
//                           are contiguous in K, so the kernel is a dot product.
//   NeonI8mm:               pairs of B^T rows interleaved in 8-byte chunks, the
//                           operand layout SMMLA expects.
//   X86Avx2 / X86Vnni*:     column panels of NR columns; inside a panel, for each
//                           group of 4 k ("k-quad") the 4 bytes of every column are
//                           adjacent: panel[k/4][c][k%4]. One vector load gives
//                           (vector bytes / 4) columns x 4 k, which the kernel
//                           multiplies by 4 bytes of an A row broadcast to every lane.
// Kp = K rounded up to 32 (zero padded); Np = N rounded up to the kernel's NR.
struct PackedB {
  Int8Kernel kernel = Int8Kernel::Scalar;
  int K = 0, N = 0, Kp = 0, Np = 0;
  Buffer<int8_t> data;
  Buffer<int8_t> zero_row;  // Kp zeros; stands in for missing rows at the M edge
  Buffer<int32_t> comp;     // [Np] 128 * sum_k B[k, j]  (X86Vnni* only: undoes the +128 on A)
  int madvise_nohuge_rc = 1, madvise_dontneed_rc = 1;  // return codes of the placement madvise calls (1 = not called)
  size_t bytes() const { return data.bytes() + comp.bytes(); }
};
int packed_k(int K);  // padded K used for activations fed to the packed kernels
void pack_b(const int8_t* B_kn, int K, int N, Int8Kernel kernel, PackedB* out);
// Page-level report (Linux): for each column block, the NUMA node of its pages against the node of the thread that
// reads it with a small-M GEMM (one block per thread), huge-page use and the madvise return codes (D-62).
void report_packed_pages(const PackedB& B, const char* name, int threads, std::FILE* out);

// Where pack_b first-touches the packed weights (D-60). Linux puts a page on the NUMA node of the
// thread that first writes it, and the default (Main) has the calling thread write everything, so
// all weights sit on one node. Block: the weights are cut into one contiguous column block per
// OpenMP thread (omp_get_max_threads() at pack time), and each thread writes its own block, which is
// what that thread reads when a small-M GEMM gives each thread one column block (auto/tiles
// decomposition at M < threads). Needs pinned threads (OMP_PROC_BIND) and the same thread count at
// run time to mean anything; the packed bytes are identical either way.
// BlockThp is Block without the MADV_NOHUGEPAGE request (to test the huge-page explanation, D-62).
enum class WeightPlace { Main, Block, BlockThp };
extern WeightPlace g_weight_place;  // set from the CLI (--place)
const char* place_name(WeightPlace p);
bool parse_place(const std::string& s, WeightPlace* p);

// Optional fused epilogue applied as each micro-tile is produced:
//   out[i,j] = act( sx[i] * sw[j] * (acc[i,j] - zx[i] * colsum[j]) + bias[j] )
// zx / colsum are only used when asym is true.
struct Epilogue {
  const float* sx = nullptr;
  const int32_t* zx = nullptr;
  const float* sw = nullptr;
  const int32_t* colsum = nullptr;
  const float* bias = nullptr;
  bool asym = false;
  bool gelu = false;

  // out[0..n) for row i, columns j0..j0+n; acc[0..n) are that row's accumulators. One loop per
  // step so each vectorises; fused (per micro-tile) and unfused (per 256-column chunk) callers run
  // the same code and get bit-identical results (explicit fma, see gelu_tanh).
  inline void apply_row(const int32_t* __restrict acc, int i, int j0, int n, float* __restrict out) const {
    const float s = sx[i];
    const float* __restrict w = sw + j0;
    const float* __restrict b = bias + j0;
    if (asym) {
      const int32_t z = zx[i];
      const int32_t* __restrict cs = colsum + j0;
      for (int j = 0; j < n; ++j) out[j] = std::fma(s * w[j], static_cast<float>(acc[j] - z * cs[j]), b[j]);
    } else {
      for (int j = 0; j < n; ++j) out[j] = std::fma(s * w[j], static_cast<float>(acc[j]), b[j]);
    }
    if (gelu) gelu_inplace(out, n);
  }
};

// C = A * B with A [M, lda] (lda >= B.Kp, columns K..Kp zero). Writes either
// raw int32 accumulators to C32 (epi == nullptr) or epilogue output to Cf.
void gemm_s8_packed(const int8_t* A, int lda, int M, const PackedB& B, int32_t* C32,
                    const Epilogue* epi, float* Cf, bool parallel);

}  // namespace ffn
