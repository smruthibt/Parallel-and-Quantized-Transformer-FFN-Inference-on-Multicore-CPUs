// Optimised INT8 GEMM: packed weights + register-blocked SIMD micro-kernels.
//
// Each micro-kernel computes an MR x NR block of int32 accumulators over the
// full (padded) K. The driver tiles C exactly like the basic parallel kernel
// and, optionally, applies the dequantise/bias/GELU epilogue while the block
// is still in registers/L1 (saving a full pass over an M x N int32 buffer).
#include "gemm.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ffn {

namespace {

constexpr int kKAlign = 32;  // K padding: one AVX2 register, two NEON registers

struct KernelShape {
  int mr, nr;
};

KernelShape shape_of(Int8Kernel k) {
  switch (k) {
    case Int8Kernel::NeonI8mm: return {4, 8};
    case Int8Kernel::NeonDot: return {4, 4};
    case Int8Kernel::X86: return {2, 4};
    default: return {4, 4};
  }
}

// ---------------------------------------------------------------- scalar ----
// a[r]: pointer to row r of A (length Kp); b: NR consecutive rows of B^T.
template <int MR, int NR>
void uk_scalar(const int8_t* const* a, const int8_t* b, int Kp, int32_t* acc) {
  for (int r = 0; r < MR; ++r) {
    for (int c = 0; c < NR; ++c) {
      const int8_t* __restrict ar = a[r];
      const int8_t* __restrict bc = b + static_cast<size_t>(c) * Kp;
      int32_t s = 0;
      for (int k = 0; k < Kp; ++k) s += static_cast<int32_t>(ar[k]) * static_cast<int32_t>(bc[k]);
      acc[r * NR + c] = s;
    }
  }
}

// ------------------------------------------------------------ NEON SDOT ----
#if defined(__ARM_FEATURE_DOTPROD)
// 4x4 block. vdotq_s32 does 16 int8 MACs into 4 int32 lanes; each accumulator
// collects partial sums for one (row, col) pair and is reduced at the end.
void uk_neon_dot_4x4(const int8_t* const* a, const int8_t* b, int Kp, int32_t* acc) {
  int32x4_t c[4][4];
  for (int r = 0; r < 4; ++r)
    for (int q = 0; q < 4; ++q) c[r][q] = vdupq_n_s32(0);
  const int8_t* b0 = b;
  const int8_t* b1 = b + Kp;
  const int8_t* b2 = b + 2 * static_cast<size_t>(Kp);
  const int8_t* b3 = b + 3 * static_cast<size_t>(Kp);
  for (int k = 0; k < Kp; k += 16) {
    const int8x16_t vb[4] = {vld1q_s8(b0 + k), vld1q_s8(b1 + k), vld1q_s8(b2 + k), vld1q_s8(b3 + k)};
    for (int r = 0; r < 4; ++r) {
      const int8x16_t va = vld1q_s8(a[r] + k);
      for (int q = 0; q < 4; ++q) c[r][q] = vdotq_s32(c[r][q], va, vb[q]);
    }
  }
  for (int r = 0; r < 4; ++r)
    for (int q = 0; q < 4; ++q) acc[r * 4 + q] = vaddvq_s32(c[r][q]);
}
#endif

// ----------------------------------------------------------- NEON SMMLA ----
#if defined(__ARM_FEATURE_MATMUL_INT8)
// 4x8 block. vmmlaq_s32(c, x, y): x holds a 2x8 int8 matrix (two rows), y holds
// another 2x8 (two weight columns, stored as rows); c (2x2 int32, row-major)
// += x * y^T -- 32 MACs per instruction vs 16 for SDOT.
// The weight operand is pre-interleaved by pack_b; activation row pairs are
// interleaved on the fly with zip1/zip2 on 64-bit lanes.
void uk_neon_i8mm_4x8(const int8_t* const* a, const int8_t* b, int Kp, int32_t* acc) {
  int32x4_t c[2][4];  // [row pair][column pair]
  for (int p = 0; p < 2; ++p)
    for (int q = 0; q < 4; ++q) c[p][q] = vdupq_n_s32(0);
  const size_t pair_stride = 2 * static_cast<size_t>(Kp);
  for (int k = 0; k < Kp; k += 16) {
    int8x16_t lo[2], hi[2];
    for (int p = 0; p < 2; ++p) {
      const int64x2_t r0 = vreinterpretq_s64_s8(vld1q_s8(a[2 * p] + k));
      const int64x2_t r1 = vreinterpretq_s64_s8(vld1q_s8(a[2 * p + 1] + k));
      lo[p] = vreinterpretq_s8_s64(vzip1q_s64(r0, r1));  // rows (2p,2p+1), k..k+7
      hi[p] = vreinterpretq_s8_s64(vzip2q_s64(r0, r1));  // rows (2p,2p+1), k+8..k+15
    }
    for (int q = 0; q < 4; ++q) {
      const int8_t* bq = b + q * pair_stride + 2 * static_cast<size_t>(k);
      const int8x16_t blo = vld1q_s8(bq);
      const int8x16_t bhi = vld1q_s8(bq + 16);
      for (int p = 0; p < 2; ++p) {
        c[p][q] = vmmlaq_s32(c[p][q], lo[p], blo);
        c[p][q] = vmmlaq_s32(c[p][q], hi[p], bhi);
      }
    }
  }
  for (int p = 0; p < 2; ++p) {
    for (int q = 0; q < 4; ++q) {
      int32_t t[4];
      vst1q_s32(t, c[p][q]);
      acc[(2 * p) * 8 + 2 * q] = t[0];
      acc[(2 * p) * 8 + 2 * q + 1] = t[1];
      acc[(2 * p + 1) * 8 + 2 * q] = t[2];
      acc[(2 * p + 1) * 8 + 2 * q + 1] = t[3];
    }
  }
}
#endif

// ------------------------------------------------------------------ x86 ----
#if defined(__AVX2__)
inline int32_t hsum_epi32(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

// acc += dot(ua, sb) in groups of 4 bytes, where ua is unsigned and sb signed.
// maddubs saturates to int16, but |a| <= 128 and |b| <= 127 keep each pair sum
// <= 32512, so no saturation occurs.
inline __m256i dot_acc(__m256i acc, __m256i ua, __m256i sb) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  return _mm256_dpbusd_epi32(acc, ua, sb);
#elif defined(__AVXVNNI__)
  return _mm256_dpbusd_avx_epi32(acc, ua, sb);
#else
  const __m256i p16 = _mm256_maddubs_epi16(ua, sb);
  return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
#endif
}

// 2x4 block. The x86 dot instructions multiply unsigned x signed bytes, so a
// signed x signed product is formed as |a| * (b * sign(a)).
void uk_x86_2x4(const int8_t* const* a, const int8_t* b, int Kp, int32_t* acc) {
  __m256i c[2][4];
  for (int r = 0; r < 2; ++r)
    for (int q = 0; q < 4; ++q) c[r][q] = _mm256_setzero_si256();
  for (int k = 0; k < Kp; k += 32) {
    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[0] + k));
    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[1] + k));
    const __m256i u0 = _mm256_abs_epi8(a0);
    const __m256i u1 = _mm256_abs_epi8(a1);
    for (int q = 0; q < 4; ++q) {
      const __m256i bq = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(b + q * static_cast<size_t>(Kp) + k));
      c[0][q] = dot_acc(c[0][q], u0, _mm256_sign_epi8(bq, a0));
      c[1][q] = dot_acc(c[1][q], u1, _mm256_sign_epi8(bq, a1));
    }
  }
  for (int r = 0; r < 2; ++r)
    for (int q = 0; q < 4; ++q) acc[r * 4 + q] = hsum_epi32(c[r][q]);
}
#endif

using UKernel = void (*)(const int8_t* const*, const int8_t*, int, int32_t*);

UKernel ukernel_for(Int8Kernel k) {
  switch (k) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    case Int8Kernel::NeonI8mm: return uk_neon_i8mm_4x8;
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    case Int8Kernel::NeonDot: return uk_neon_dot_4x4;
#endif
#if defined(__AVX2__)
    case Int8Kernel::X86: return uk_x86_2x4;
#endif
    default: return uk_scalar<4, 4>;
  }
}

// Offset of the packed panel that starts at output column j.
size_t panel_offset(Int8Kernel k, int j, int Kp) {
  if (k == Int8Kernel::NeonI8mm) return static_cast<size_t>(j / 2) * 2 * Kp;  // pair index * pair stride
  return static_cast<size_t>(j) * Kp;
}

}  // namespace

const char* kernel_name(Int8Kernel k) {
  switch (k) {
    case Int8Kernel::Auto: return "auto";
    case Int8Kernel::Scalar: return "scalar";
    case Int8Kernel::NeonDot: return "neon_dot";
    case Int8Kernel::NeonI8mm: return "neon_i8mm";
    case Int8Kernel::X86: return "x86";
  }
  return "?";
}

const char* x86_kernel_flavor() {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  return "avx512-vnni (256-bit vpdpbusd)";
#elif defined(__AVXVNNI__)
  return "avx-vnni (vpdpbusd)";
#elif defined(__AVX2__)
  return "avx2 (vpmaddubsw + vpmaddwd)";
#else
  return "unavailable";
#endif
}

bool kernel_available(Int8Kernel k) {
  switch (k) {
    case Int8Kernel::Auto:
    case Int8Kernel::Scalar: return true;
    case Int8Kernel::NeonDot:
#if defined(__ARM_FEATURE_DOTPROD)
      return true;
#else
      return false;
#endif
    case Int8Kernel::NeonI8mm:
#if defined(__ARM_FEATURE_MATMUL_INT8)
      return true;
#else
      return false;
#endif
    case Int8Kernel::X86:
#if defined(__AVX2__)
      return true;
#else
      return false;
#endif
  }
  return false;
}

Int8Kernel resolve_kernel(Int8Kernel k) {
  if (k != Int8Kernel::Auto) return k;
  for (Int8Kernel c : {Int8Kernel::NeonI8mm, Int8Kernel::NeonDot, Int8Kernel::X86})
    if (kernel_available(c)) return c;
  return Int8Kernel::Scalar;
}

bool parse_kernel(const std::string& s, Int8Kernel* out) {
  for (Int8Kernel k : {Int8Kernel::Auto, Int8Kernel::Scalar, Int8Kernel::NeonDot, Int8Kernel::NeonI8mm,
                       Int8Kernel::X86}) {
    if (s == kernel_name(k)) {
      *out = k;
      return true;
    }
  }
  if (s == "avx2" || s == "vnni") {
    *out = Int8Kernel::X86;
    return true;
  }
  return false;
}

int packed_k(int K) { return round_up_int(K, kKAlign); }

void pack_b(const int8_t* B_kn, int K, int N, Int8Kernel kernel, PackedB* out) {
  kernel = resolve_kernel(kernel);
  const KernelShape s = shape_of(kernel);
  out->kernel = kernel;
  out->K = K;
  out->N = N;
  out->Kp = packed_k(K);
  out->Np = round_up_int(N, s.nr);
  out->data.resize(static_cast<size_t>(out->Np) * out->Kp);
  out->zero_row.resize(out->Kp);
  int8_t* d = out->data.data();
  const int Kp = out->Kp;
  if (kernel == Int8Kernel::NeonI8mm) {
    // Pair p holds B^T rows 2p and 2p+1, interleaved in 8-byte chunks:
    //   [row 2p: k0..k7][row 2p+1: k0..k7][row 2p: k8..k15][row 2p+1: k8..k15] ...
    for (int j = 0; j < N; ++j) {
      int8_t* pair = d + static_cast<size_t>(j / 2) * 2 * Kp;
      const int half = j & 1;
      for (int k = 0; k < K; ++k) pair[(k / 8) * 16 + half * 8 + (k % 8)] = B_kn[static_cast<size_t>(k) * N + j];
    }
  } else {
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < K; ++k) d[static_cast<size_t>(j) * Kp + k] = B_kn[static_cast<size_t>(k) * N + j];
  }
}

void gemm_s8_packed(const int8_t* A, int lda, int M, const PackedB& B, int32_t* C32, const Epilogue* epi,
                    float* Cf, bool parallel) {
  const Int8Kernel kern = B.kernel;
  const KernelShape s = shape_of(kern);
  const UKernel uk = ukernel_for(kern);
  const int N = B.N, Kp = B.Kp;
  const Tiling t = choose_tiling(M, N, parallel ? max_threads() : 1, std::max(32, s.nr), s.mr);
  const int mb = ceil_div(M, t.tm), nb = ceil_div(N, t.tn);
  const int8_t* zero = B.zero_row.data();

#pragma omp parallel for collapse(2) schedule(runtime) if (parallel)
  for (int bi = 0; bi < mb; ++bi) {
    for (int bj = 0; bj < nb; ++bj) {
      const int i0 = bi * t.tm, i1 = std::min(M, i0 + t.tm);
      const int j0 = bj * t.tn, j1 = std::min(N, j0 + t.tn);
      int32_t acc[8 * 8];
      const int8_t* rows[8];
      // Column panels outermost: one NR x Kp weight panel stays in L1 while it
      // is reused for every row group of the tile.
      for (int j = j0; j < j1; j += s.nr) {
        const int8_t* panel = B.data.data() + panel_offset(kern, j, Kp);
        const int nc = std::min(s.nr, j1 - j);
        for (int i = i0; i < i1; i += s.mr) {
          const int nrows = std::min(s.mr, i1 - i);
          for (int r = 0; r < s.mr; ++r) rows[r] = r < nrows ? A + static_cast<size_t>(i + r) * lda : zero;
          uk(rows, panel, Kp, acc);
          for (int r = 0; r < nrows; ++r) {
            if (epi) {
              float* out = Cf + static_cast<size_t>(i + r) * N;
              for (int c = 0; c < nc; ++c) out[j + c] = epi->apply(acc[r * s.nr + c], i + r, j + c);
            } else {
              int32_t* out = C32 + static_cast<size_t>(i + r) * N;
              for (int c = 0; c < nc; ++c) out[j + c] = acc[r * s.nr + c];
            }
          }
        }
      }
    }
  }
}

}  // namespace ffn
