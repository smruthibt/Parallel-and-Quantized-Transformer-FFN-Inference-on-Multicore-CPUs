// Matrix-multiplication kernels.
//
// All matrices are row-major. B ("weights") is stored [K, N] for the FP32 and
// basic INT8 kernels, which is the GPT-2 Conv1D layout. The optimised INT8
// kernels use a one-time repacked copy of B (see PackedB).
#pragma once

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
  Auto,       // best available on this build
  Scalar,     // portable packed dot-product kernel (compiler auto-vectorised)
  NeonDot,    // ARMv8.2 SDOT     (__ARM_FEATURE_DOTPROD)
  NeonI8mm,   // ARMv8.6 SMMLA    (__ARM_FEATURE_MATMUL_INT8)
  X86,        // AVX2 maddubs, or VNNI vpdpbusd when compiled with AVX-VNNI / AVX512-VNNI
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
// Kp = K rounded up to 32 (zero padded); Np = N rounded up to the kernel's NR.
struct PackedB {
  Int8Kernel kernel = Int8Kernel::Scalar;
  int K = 0, N = 0, Kp = 0, Np = 0;
  Buffer<int8_t> data;
  Buffer<int8_t> zero_row;  // Kp zeros; stands in for missing rows at the M edge
  size_t bytes() const { return data.bytes(); }
};
int packed_k(int K);  // padded K used for activations fed to the packed kernels
void pack_b(const int8_t* B_kn, int K, int N, Int8Kernel kernel, PackedB* out);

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

  inline float apply(int32_t acc, int i, int j) const {
    const int32_t a = asym ? acc - zx[i] * colsum[j] : acc;
    const float v = sx[i] * sw[j] * static_cast<float>(a) + bias[j];
    return gelu ? gelu_tanh(v) : v;
  }
};

// C = A * B with A [M, lda] (lda >= B.Kp, columns K..Kp zero). Writes either
// raw int32 accumulators to C32 (epi == nullptr) or epilogue output to Cf.
void gemm_s8_packed(const int8_t* A, int lda, int M, const PackedB& B, int32_t* C32,
                    const Epilogue* epi, float* Cf, bool parallel);

}  // namespace ffn
