// Optimised INT8 GEMM: packed weights + register-blocked SIMD micro-kernels.
//
// Each micro-kernel computes an MR x NR block of int32 accumulators over the
// full (padded) K. The driver tiles C exactly like the basic parallel kernel
// and, optionally, applies the dequantise/bias/GELU epilogue while the block
// is still in L1 (saving a full pass over an M x N int32 buffer).
//
// Two kernel families (decisions.md D-11..D-14, D-46):
//  * dot-product layout (Scalar, NeonDot, X86): B^T rows, one accumulator vector
//    per (row, column), reduced horizontally at the end; NeonI8mm is the SMMLA
//    variant of this layout. Missing rows at the M edge are fed as zero rows.
//  * broadcast layout (X86Avx2, X86Vnni256, X86Vnni512): k-quad packed panels;
//    4 bytes of an A row are broadcast to every lane and multiplied with one
//    vector of (columns x 4 k) weights, so each accumulator lane is one output
//    element and no horizontal reduction is needed. One template instance per
//    row count 1..MR, so M = 1 does no work on padding rows.
#include "gemm.h"
#include "numa_report.h"
#include "sysinfo.h"

#include <map>
#include <string>

#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ffn {

namespace {

constexpr int kKAlign = 32;  // K padding: one AVX2 register, two NEON registers, 8 k-quads
constexpr int kMaxMR = 4, kMaxNR = 64;

// a[r]: pointer to row r of A (length Kp); b: the kernel's weight panel for
// columns j..j+NR; comp: compensation for columns j..j+NR (broadcast VNNI only);
// acc: [MR][NR] int32 output, row-major.
using UKernel = void (*)(const int8_t* const* a, const int8_t* b, int Kp, const int32_t* comp, int32_t* acc);

struct KernelInfo {
  int mr = 4, nr = 4;
  bool kquad = false;          // broadcast (k-quad panel) layout
  bool needs_comp = false;     // kernel adds 128 to A; pack_b stores 128*colsum
  UKernel uk[kMaxMR] = {};     // uk[R-1] computes R rows; dot-layout kernels: all MR (zero rows)
};

// ---------------------------------------------------------------- scalar ----
template <int MR, int NR>
void uk_scalar(const int8_t* const* a, const int8_t* b, int Kp, const int32_t*, int32_t* acc) {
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
void uk_neon_dot_4x4(const int8_t* const* a, const int8_t* b, int Kp, const int32_t*, int32_t* acc) {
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
void uk_neon_i8mm_4x8(const int8_t* const* a, const int8_t* b, int Kp, const int32_t*, int32_t* acc) {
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

inline int32_t load_quad(const int8_t* p) {  // 4 bytes of an A row as one int32 (for broadcasting)
  int32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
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

// First x86 kernel (kept for comparison, D-46). 2x4 block in the dot-product
// layout. The x86 dot instructions multiply unsigned x signed bytes, so a
// signed x signed product is formed as |a| * (b * sign(a)).
void uk_x86_2x4(const int8_t* const* a, const int8_t* b, int Kp, const int32_t*, int32_t* acc) {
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

// Broadcast kernels. KU independent accumulator sets over interleaved k-quads
// keep enough dependency chains in flight when R is small (latency hiding);
// they are summed at the end. Kp/4 is a multiple of 8, so KU in {1, 2, 4} divides it.
constexpr int ku_for(int R) { return R == 1 ? 4 : (R == 2 ? 2 : 1); }

// AVX2 (no VNNI): 4x16, two ymm of 8 columns each. Signed x signed via
// |a| * sign(b, a) as in the first kernel (exact; no int16 saturation).
template <int R>
void uk_avx2_bcast(const int8_t* const* a, const int8_t* b, int Kp, const int32_t*, int32_t* acc) {
  constexpr int NV = 2, NR = 16, KU = ku_for(R);
  __m256i c[KU][R][NV];
  for (int u = 0; u < KU; ++u)
    for (int r = 0; r < R; ++r)
      for (int v = 0; v < NV; ++v) c[u][r][v] = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi16(1);
  for (int k = 0; k < Kp; k += 4 * KU) {
    for (int u = 0; u < KU; ++u) {
      const int kk = k + 4 * u;
      const int8_t* bk = b + static_cast<size_t>(kk) * NR;  // k-quad kk/4 starts at (kk/4)*NR*4
      __m256i vb[NV];
      for (int v = 0; v < NV; ++v) vb[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk + 32 * v));
      for (int r = 0; r < R; ++r) {
        const __m256i va = _mm256_set1_epi32(load_quad(a[r] + kk));
        const __m256i ua = _mm256_abs_epi8(va);
        for (int v = 0; v < NV; ++v) {
          const __m256i p16 = _mm256_maddubs_epi16(ua, _mm256_sign_epi8(vb[v], va));
          c[u][r][v] = _mm256_add_epi32(c[u][r][v], _mm256_madd_epi16(p16, ones));
        }
      }
    }
  }
  for (int r = 0; r < R; ++r)
    for (int v = 0; v < NV; ++v) {
      __m256i s = c[0][r][v];
      for (int u = 1; u < KU; ++u) s = _mm256_add_epi32(s, c[u][r][v]);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + r * NR + 8 * v), s);
    }
}
#endif  // __AVX2__

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
// VNNI, 256-bit EVEX (32 ymm registers): 4x32, four ymm of 8 columns.
// vpdpbusd multiplies unsigned bytes (first source) by signed bytes (second),
// so A is shifted to unsigned: a + 128 = a ^ 0x80. Then
//   sum_k (a+128) b = sum_k a b + 128 sum_k b,
// and the kernel subtracts comp[j] = 128 sum_k b[k, j] (from pack_b) at the end:
// exact in int32 (|sum| <= Kp * 255 * 127 < 2^31 for Kp < 66 000).
template <int R>
void uk_vnni256_bcast(const int8_t* const* a, const int8_t* b, int Kp, const int32_t* comp, int32_t* acc) {
  constexpr int NV = 4, NR = 32, KU = ku_for(R);
  __m256i c[KU][R][NV];
  for (int u = 0; u < KU; ++u)
    for (int r = 0; r < R; ++r)
      for (int v = 0; v < NV; ++v) c[u][r][v] = _mm256_setzero_si256();
  for (int k = 0; k < Kp; k += 4 * KU) {
    for (int u = 0; u < KU; ++u) {
      const int kk = k + 4 * u;
      const int8_t* bk = b + static_cast<size_t>(kk) * NR;
      __m256i vb[NV];
      for (int v = 0; v < NV; ++v) vb[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk + 32 * v));
      for (int r = 0; r < R; ++r) {
        const __m256i va = _mm256_set1_epi32(load_quad(a[r] + kk) ^ static_cast<int32_t>(0x80808080u));
        for (int v = 0; v < NV; ++v) c[u][r][v] = _mm256_dpbusd_epi32(c[u][r][v], va, vb[v]);
      }
    }
  }
  for (int v = 0; v < NV; ++v) {
    const __m256i cv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(comp + 8 * v));
    for (int r = 0; r < R; ++r) {
      __m256i s = c[0][r][v];
      for (int u = 1; u < KU; ++u) s = _mm256_add_epi32(s, c[u][r][v]);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + r * NR + 8 * v), _mm256_sub_epi32(s, cv));
    }
  }
}
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// VNNI, 512-bit: 4x64, four zmm of 16 columns; otherwise as uk_vnni256_bcast.
template <int R>
void uk_vnni512_bcast(const int8_t* const* a, const int8_t* b, int Kp, const int32_t* comp, int32_t* acc) {
  constexpr int NV = 4, NR = 64, KU = ku_for(R);
  __m512i c[KU][R][NV];
  for (int u = 0; u < KU; ++u)
    for (int r = 0; r < R; ++r)
      for (int v = 0; v < NV; ++v) c[u][r][v] = _mm512_setzero_si512();
  for (int k = 0; k < Kp; k += 4 * KU) {
    for (int u = 0; u < KU; ++u) {
      const int kk = k + 4 * u;
      const int8_t* bk = b + static_cast<size_t>(kk) * NR;
      __m512i vb[NV];
      for (int v = 0; v < NV; ++v) vb[v] = _mm512_loadu_si512(bk + 64 * v);
      for (int r = 0; r < R; ++r) {
        const __m512i va = _mm512_set1_epi32(load_quad(a[r] + kk) ^ static_cast<int32_t>(0x80808080u));
        for (int v = 0; v < NV; ++v) c[u][r][v] = _mm512_dpbusd_epi32(c[u][r][v], va, vb[v]);
      }
    }
  }
  for (int v = 0; v < NV; ++v) {
    const __m512i cv = _mm512_loadu_si512(comp + 16 * v);
    for (int r = 0; r < R; ++r) {
      __m512i s = c[0][r][v];
      for (int u = 1; u < KU; ++u) s = _mm512_add_epi32(s, c[u][r][v]);
      _mm512_storeu_si512(acc + r * NR + 16 * v, _mm512_sub_epi32(s, cv));
    }
  }
}
#endif

KernelInfo info_of(Int8Kernel k) {
  KernelInfo ki;
  auto all = [&ki](UKernel f) {
    for (int r = 0; r < kMaxMR; ++r) ki.uk[r] = f;
  };
  switch (k) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    case Int8Kernel::NeonI8mm:
      ki.mr = 4, ki.nr = 8;
      all(uk_neon_i8mm_4x8);
      return ki;
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    case Int8Kernel::NeonDot:
      ki.mr = 4, ki.nr = 4;
      all(uk_neon_dot_4x4);
      return ki;
#endif
#if defined(__AVX2__)
    case Int8Kernel::X86:
      ki.mr = 2, ki.nr = 4;
      all(uk_x86_2x4);
      return ki;
    case Int8Kernel::X86Avx2:
      ki.mr = 4, ki.nr = 16, ki.kquad = true;
      ki.uk[0] = uk_avx2_bcast<1>, ki.uk[1] = uk_avx2_bcast<2>, ki.uk[2] = uk_avx2_bcast<3>,
      ki.uk[3] = uk_avx2_bcast<4>;
      return ki;
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    case Int8Kernel::X86Vnni256:
      ki.mr = 4, ki.nr = 32, ki.kquad = true, ki.needs_comp = true;
      ki.uk[0] = uk_vnni256_bcast<1>, ki.uk[1] = uk_vnni256_bcast<2>, ki.uk[2] = uk_vnni256_bcast<3>,
      ki.uk[3] = uk_vnni256_bcast<4>;
      return ki;
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    case Int8Kernel::X86Vnni512:
      ki.mr = 4, ki.nr = 64, ki.kquad = true, ki.needs_comp = true;
      ki.uk[0] = uk_vnni512_bcast<1>, ki.uk[1] = uk_vnni512_bcast<2>, ki.uk[2] = uk_vnni512_bcast<3>,
      ki.uk[3] = uk_vnni512_bcast<4>;
      return ki;
#endif
    default:
      ki.mr = 4, ki.nr = 4;
      all(uk_scalar<4, 4>);
      return ki;
  }
}

// Offset of the packed panel that starts at output column j (j is a multiple of NR).
size_t panel_offset(Int8Kernel k, int j, int Kp) {
  if (k == Int8Kernel::NeonI8mm) return static_cast<size_t>(j / 2) * 2 * Kp;  // pair index * pair stride
  return static_cast<size_t>(j) * Kp;  // dot layout: column j's row; k-quad layout: j/NR panels of NR*Kp
}

}  // namespace

const char* kernel_name(Int8Kernel k) {
  switch (k) {
    case Int8Kernel::Auto: return "auto";
    case Int8Kernel::Scalar: return "scalar";
    case Int8Kernel::NeonDot: return "neon_dot";
    case Int8Kernel::NeonI8mm: return "neon_i8mm";
    case Int8Kernel::X86: return "x86";
    case Int8Kernel::X86Avx2: return "x86_avx2";
    case Int8Kernel::X86Vnni256: return "x86_vnni256";
    case Int8Kernel::X86Vnni512: return "x86_vnni512";
  }
  return "?";
}

const char* x86_kernel_flavor() {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  return "x86 (2x4) = 256-bit vpdpbusd; x86_avx2 4x16 maddubs; x86_vnni256 4x32; x86_vnni512 4x64";
#elif defined(__AVXVNNI__)
  return "x86 (2x4) = avx-vnni vpdpbusd; x86_avx2 4x16 maddubs";
#elif defined(__AVX2__)
  return "x86 (2x4) = avx2 maddubs; x86_avx2 4x16 maddubs";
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
    case Int8Kernel::X86Avx2:
#if defined(__AVX2__)
      return true;
#else
      return false;
#endif
    case Int8Kernel::X86Vnni256:
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
      return true;
#else
      return false;
#endif
    case Int8Kernel::X86Vnni512:
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
      return true;
#else
      return false;
#endif
  }
  return false;
}

Int8Kernel resolve_kernel(Int8Kernel k) {
  if (k != Int8Kernel::Auto) return k;
#if defined(__APPLE__) && defined(__ARM_FEATURE_DOTPROD)
  // Step 16: paired repeats favor SDOT on the measured M2 Pro. Do not
  // extrapolate this tuning choice to unmeasured ARM cores (D-64).
  static const bool prefer_sdot = cpu_model() == "Apple M2 Pro";
  if (prefer_sdot) return Int8Kernel::NeonDot;
#endif
  for (Int8Kernel c : {Int8Kernel::NeonI8mm, Int8Kernel::NeonDot, Int8Kernel::X86Vnni512, Int8Kernel::X86Vnni256,
                       Int8Kernel::X86Avx2})
    if (kernel_available(c)) return c;
  return Int8Kernel::Scalar;
}

bool parse_kernel(const std::string& s, Int8Kernel* out) {
  for (Int8Kernel k : {Int8Kernel::Auto, Int8Kernel::Scalar, Int8Kernel::NeonDot, Int8Kernel::NeonI8mm,
                       Int8Kernel::X86, Int8Kernel::X86Avx2, Int8Kernel::X86Vnni256, Int8Kernel::X86Vnni512}) {
    if (s == kernel_name(k)) {
      *out = k;
      return true;
    }
  }
  return false;
}

int packed_k(int K) { return round_up_int(K, kKAlign); }

WeightPlace g_weight_place = WeightPlace::Main;
const char* place_name(WeightPlace p) {
  return p == WeightPlace::Block ? "block" : p == WeightPlace::BlockThp ? "block_thp" : "main";
}
bool parse_place(const std::string& s, WeightPlace* p) {
  if (s == "main") *p = WeightPlace::Main;
  else if (s == "block") *p = WeightPlace::Block;
  else if (s == "block_thp") *p = WeightPlace::BlockThp;
  else return false;
  return true;
}

void pack_b(const int8_t* B_kn, int K, int N, Int8Kernel kernel, PackedB* out) {
  kernel = resolve_kernel(kernel);
  const KernelInfo ki = info_of(kernel);
  out->kernel = kernel;
  out->K = K;
  out->N = N;
  out->Kp = packed_k(K);
  out->Np = round_up_int(N, ki.nr);
  const size_t total = static_cast<size_t>(out->Np) * out->Kp;
  const bool block = g_weight_place != WeightPlace::Main;
  if (block) {
    out->data.resize_uninit(total);  // first touch happens in the loop below
#if defined(__linux__)
    // Transparent huge pages would make the first touch place a whole 2 MB page (several threads'
    // blocks of a 4 MB matrix) on one node, so ask for 4 KB pages, and drop any pages malloc recycled
    // from an earlier use so that every page is faulted in by the thread that fills it (D-60).
    // Only whole pages strictly inside the allocation are touched; failures are ignored (best effort).
    const uintptr_t pg = 4096, a = reinterpret_cast<uintptr_t>(out->data.data());
    const uintptr_t lo = (a + pg - 1) & ~(pg - 1), hi = (a + total) & ~(pg - 1);
    if (hi > lo) {
      if (g_weight_place == WeightPlace::Block)
        out->madvise_nohuge_rc = madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_NOHUGEPAGE);
      out->madvise_dontneed_rc = madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_DONTNEED);
    }
#endif
  } else {
    out->data.resize(total);
  }
  out->zero_row.resize(out->Kp);
  int8_t* d = out->data.data();
  const int Kp = out->Kp, Np = out->Np;

  // Fill the packed bytes of output columns [j0, j1).
  auto fill = [&](int j0, int j1) {
    if (kernel == Int8Kernel::NeonI8mm) {
      // Pair p holds B^T rows 2p and 2p+1, interleaved in 8-byte chunks:
      //   [row 2p: k0..k7][row 2p+1: k0..k7][row 2p: k8..k15][row 2p+1: k8..k15] ...
      for (int j = j0; j < j1; ++j) {
        int8_t* pair = d + static_cast<size_t>(j / 2) * 2 * Kp;
        const int half = j & 1;
        for (int k = 0; k < K; ++k) pair[(k / 8) * 16 + half * 8 + (k % 8)] = B_kn[static_cast<size_t>(k) * N + j];
      }
    } else if (ki.kquad) {
      // Panel of NR columns: [k/4][c][k%4].
      const int NR = ki.nr;
      for (int j = j0; j < j1; ++j) {
        int8_t* panel = d + static_cast<size_t>(j / NR) * NR * Kp;
        const int c = j % NR;
        for (int k = 0; k < K; ++k)
          panel[static_cast<size_t>(k / 4) * NR * 4 + c * 4 + (k % 4)] = B_kn[static_cast<size_t>(k) * N + j];
      }
    } else {
      for (int j = j0; j < j1; ++j)
        for (int k = 0; k < K; ++k) d[static_cast<size_t>(j) * Kp + k] = B_kn[static_cast<size_t>(k) * N + j];
    }
  };

  if (!block) {
    fill(0, N);
  } else {
    // One block of tn columns per thread; tn is a multiple of NR so blocks never split a panel.
    const int tn = round_up_int(ceil_div(N, max_threads()), std::max(32, ki.nr));
    const int nb = ceil_div(N, tn);
#pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; ++b) {
      const int j0 = b * tn, j1 = std::min(N, j0 + tn);
      const int jend = b == nb - 1 ? Np : std::min(Np, j0 + tn);  // the last block also owns the padding columns
      const size_t lo = panel_offset(kernel, j0, Kp), hi = panel_offset(kernel, jend, Kp);
      std::memset(d + lo, 0, hi - lo);  // first touch + zero (k and column padding)
      fill(j0, j1);
    }
  }
  out->comp.resize(0);
  if (ki.needs_comp) {
    out->comp.resize(out->Np);  // zero for padding columns
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < N; ++j) out->comp[j] += 128 * static_cast<int32_t>(B_kn[static_cast<size_t>(k) * N + j]);
  }
}

void report_packed_pages(const PackedB& B, const char* name, int threads, std::FILE* out) {
  std::vector<int> nodes;
  if (B.data.empty() || !page_nodes(B.data.data(), B.data.bytes(), &nodes)) {
    std::fprintf(out, "#   %-10s page nodes unavailable\n", name);
    return;
  }
  threads = std::max(1, threads);
  const KernelInfo ki = info_of(B.kernel);
  const int Kp = B.Kp, Np = B.Np;
  const uintptr_t base = reinterpret_cast<uintptr_t>(B.data.data());
  const uintptr_t first_page = base & ~static_cast<uintptr_t>(4095);
  auto page_of = [&](size_t off) { return static_cast<size_t>((base + off - first_page) / 4096); };

  // CPU and NUMA node of every OpenMP thread (threads are pinned by OMP_PROC_BIND in the cluster runs)
  std::vector<int> cpu(threads, -1);
#if defined(__linux__)
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
  {
    const int t = omp_get_thread_num();
    if (t < threads) cpu[t] = sched_getcpu();
  }
#else
  cpu[0] = sched_getcpu();
#endif
#endif
  std::vector<int> tnode(threads, -1);
  for (int t = 0; t < threads; ++t) tnode[t] = cpu_node(cpu[t]);

  // The blocks pack_b(--place=block) creates and the auto/tiles decomposition gives each thread at small M.
  const int tn = round_up_int(ceil_div(B.N, threads), std::max(32, ki.nr));
  const int nb = ceil_div(B.N, tn);
  std::map<int, size_t> total;
  size_t local = 0, counted = 0;
  std::fprintf(out, "#   %s: %zu B, %zu pages, huge pages in its mapping %ld kB, madvise(NOHUGEPAGE) rc %d, madvise(DONTNEED) rc %d\n",
               name, B.data.bytes(), nodes.size(), vma_huge_kb(B.data.data()), B.madvise_nohuge_rc, B.madvise_dontneed_rc);
  std::fprintf(out, "#     block thread cpu node  pages  pages per node           on the reader's node\n");
  for (int b = 0; b < nb; ++b) {
    const int j0 = b * tn;
    const int jend = b == nb - 1 ? Np : std::min(Np, j0 + tn);
    const size_t lo = page_of(panel_offset(B.kernel, j0, Kp)), hi = page_of(panel_offset(B.kernel, jend, Kp) - 1);
    std::map<int, size_t> h;
    size_t here = 0, n = 0;
    for (size_t pgi = lo; pgi <= hi && pgi < nodes.size(); ++pgi) {
      if (nodes[pgi] < 0) continue;
      ++h[nodes[pgi]];
      ++n;
      if (nodes[pgi] == tnode[b % threads]) ++here;
    }
    local += here;
    counted += n;
    std::string hs;
    for (const auto& kv : h) hs += (hs.empty() ? "" : " ") + std::to_string(kv.first) + ":" + std::to_string(kv.second);
    std::fprintf(out, "#     %5d %6d %3d %4d %6zu  %-24s %5.0f%%\n", b, b % threads, cpu[b % threads], tnode[b % threads], n,
                 hs.c_str(), n ? 100.0 * here / n : 0.0);
  }
  for (int nd : nodes)
    if (nd >= 0) ++total[nd];  // each page once (boundary pages belong to two blocks above)
  std::string ts;
  for (const auto& kv : total) ts += (ts.empty() ? "" : ", ") + std::to_string(kv.first) + ":" + std::to_string(kv.second);
  std::fprintf(out, "#     %s: nodes {%s}; %.0f%% of the pages are on the node of the thread that reads their block\n", name,
               ts.c_str(), counted ? 100.0 * local / counted : 0.0);
}

void gemm_s8_packed(const int8_t* A, int lda, int M, const PackedB& B, int32_t* C32, const Epilogue* epi,
                    float* Cf, bool parallel) {
  const Int8Kernel kern = B.kernel;
  const KernelInfo ki = info_of(kern);
  const int N = B.N, Kp = B.Kp;
  const Tiling t = choose_tiling(M, N, parallel ? max_threads() : 1, std::max(32, ki.nr), ki.mr);
  const int mb = ceil_div(M, t.tm), nb = ceil_div(N, t.tn);
  const int8_t* zero = B.zero_row.data();
  const int32_t* comp = B.comp.empty() ? nullptr : B.comp.data();

#pragma omp parallel for collapse(2) schedule(runtime) if (parallel)
  for (int bi = 0; bi < mb; ++bi) {
    for (int bj = 0; bj < nb; ++bj) {
      const int i0 = bi * t.tm, i1 = std::min(M, i0 + t.tm);
      const int j0 = bj * t.tn, j1 = std::min(N, j0 + t.tn);
      alignas(64) int32_t acc[kMaxMR * kMaxNR];
      const int8_t* rows[kMaxMR];
      // Column panels outermost: one NR x Kp weight panel stays in L1/L2 while
      // it is reused for every row group of the tile.
      for (int j = j0; j < j1; j += ki.nr) {
        const int8_t* panel = B.data.data() + panel_offset(kern, j, Kp);
        const int nc = std::min(ki.nr, j1 - j);
        for (int i = i0; i < i1; i += ki.mr) {
          const int nrows = std::min(ki.mr, i1 - i);
          for (int r = 0; r < ki.mr; ++r) rows[r] = r < nrows ? A + static_cast<size_t>(i + r) * lda : zero;
          ki.uk[nrows - 1](rows, panel, Kp, comp ? comp + j : nullptr, acc);
          for (int r = 0; r < nrows; ++r) {
            const int32_t* ar = acc + r * ki.nr;
            if (epi) {
              epi->apply_row(ar, i + r, j, nc, Cf + static_cast<size_t>(i + r) * N + j);
            } else {
              std::memcpy(C32 + static_cast<size_t>(i + r) * N + j, ar, sizeof(int32_t) * nc);
            }
          }
        }
      }
    }
  }
}

}  // namespace ffn
