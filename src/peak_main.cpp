// ffn_peak: measured compute ceilings for the roofline (decisions.md D-49).
//
// For every SIMD multiply-accumulate form the kernels use, run a register-only loop with enough
// independent accumulators to cover latency x throughput, on 1 thread and on every thread of the
// current OpenMP team (OMP_NUM_THREADS / OMP_PLACES apply). Prints multiply-adds per second and
// per cycle-equivalent (ops = 2 x MACs). Nothing touches memory inside the timed loop.
//
//   ./build/ffn_peak                     # all forms available in this build, 1 and N threads
//   ./build/ffn_peak --threads=1,8,16
#include <cstdio>
#include <string>
#include <vector>

#include "common.h"
#include "sysinfo.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace ffn;

namespace {

constexpr long kIters = 20'000'000;  // per thread; each iteration does `chains` instructions

// Each form returns the number of multiply-adds it performed; the volatile sink keeps results alive.
volatile int64_t g_sink;

template <class V>
inline void keep(const V& v) {
  int64_t x;
  std::memcpy(&x, &v, sizeof(x));
  g_sink = g_sink + x;
}

#define REP12(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11)
#define REP16(X) REP12(X) X(12) X(13) X(14) X(15)

#if defined(__AVX2__) && defined(__FMA__)
double fp32_fma_256(long n) {
  volatile float seed = 1e-7f;
  const __m256 a = _mm256_set1_ps(seed), b = _mm256_set1_ps(1.0f - seed);
#define D(i) __m256 c##i = _mm256_set1_ps(static_cast<float>(i));
  REP12(D)
#undef D
  for (long it = 0; it < n; ++it) {
#define F(i) c##i = _mm256_fmadd_ps(a, b, c##i);
    REP12(F)
#undef F
    __asm__ volatile("" ::: "memory");
  }
#define K(i) keep(c##i);
  REP12(K)
#undef K
  return 12.0 * 8 * n;
}

// AVX2 INT8 as the kernels do it: maddubs (u8 x s8 -> 16-bit pairs) + madd with ones (-> int32) + add.
// The multiplies do not depend on the accumulator, so `a` is made opaque every iteration (empty asm)
// to stop the compiler hoisting them, and each chain gets its own b so they are not shared (CSE).
// Six chains: 6 acc + 6 b + a + ones fit in the 16 ymm registers; the chains are throughput-bound
// (only the add depends on the previous iteration).
#define REP6(X) X(0) X(1) X(2) X(3) X(4) X(5)
double int8_maddubs_256(long n) {
  volatile int seed = 3;
  __m256i a = _mm256_set1_epi8(static_cast<char>(seed));
  const __m256i ones = _mm256_set1_epi16(1);
#define D(i) __m256i c##i = _mm256_set1_epi32(i); const __m256i b##i = _mm256_set1_epi8(static_cast<char>(seed + i));
  REP6(D)
#undef D
  for (long it = 0; it < n; ++it) {
    __asm__ volatile("" : "+x"(a));
#define F(i) c##i = _mm256_add_epi32(c##i, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b##i), ones));
    REP6(F)
#undef F
  }
#define K(i) keep(c##i);
  REP6(K)
#undef K
  return 6.0 * 32 * n;
}

// Signed x signed as in x86 / x86_avx2: |a| * sign(b, a), then maddubs + madd + add.
double int8_sign_maddubs_256(long n) {
  volatile int seed = 3;
  __m256i a = _mm256_set1_epi8(static_cast<char>(-seed));
  const __m256i ones = _mm256_set1_epi16(1);
#define D(i) __m256i c##i = _mm256_set1_epi32(i); const __m256i b##i = _mm256_set1_epi8(static_cast<char>(seed + i));
  REP6(D)
#undef D
  for (long it = 0; it < n; ++it) {
    __asm__ volatile("" : "+x"(a));
    const __m256i ua = _mm256_abs_epi8(a);
#define F(i) c##i = _mm256_add_epi32(c##i, _mm256_madd_epi16(_mm256_maddubs_epi16(ua, _mm256_sign_epi8(b##i, a)), ones));
    REP6(F)
#undef F
  }
#define K(i) keep(c##i);
  REP6(K)
#undef K
  return 6.0 * 32 * n;
}
#endif

#if defined(__AVX512F__)
double fp32_fma_512(long n) {
  volatile float seed = 1e-7f;
  const __m512 a = _mm512_set1_ps(seed), b = _mm512_set1_ps(1.0f - seed);
#define D(i) __m512 c##i = _mm512_set1_ps(static_cast<float>(i));
  REP16(D)
#undef D
  for (long it = 0; it < n; ++it) {
#define F(i) c##i = _mm512_fmadd_ps(a, b, c##i);
    REP16(F)
#undef F
    __asm__ volatile("" ::: "memory");
  }
#define K(i) keep(c##i);
  REP16(K)
#undef K
  return 16.0 * 16 * n;
}
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
double int8_vnni_256(long n) {
  volatile int seed = 3;
  const __m256i a = _mm256_set1_epi8(static_cast<char>(seed)), b = _mm256_set1_epi8(static_cast<char>(seed + 1));
#define D(i) __m256i c##i = _mm256_set1_epi32(i);
  REP16(D)
#undef D
  for (long it = 0; it < n; ++it) {
#define F(i) c##i = _mm256_dpbusd_epi32(c##i, a, b);
    REP16(F)
#undef F
    __asm__ volatile("" ::: "memory");
  }
#define K(i) keep(c##i);
  REP16(K)
#undef K
  return 16.0 * 32 * n;
}
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
double int8_vnni_512(long n) {
  volatile int seed = 3;
  const __m512i a = _mm512_set1_epi8(static_cast<char>(seed)), b = _mm512_set1_epi8(static_cast<char>(seed + 1));
#define D(i) __m512i c##i = _mm512_set1_epi32(i);
  REP16(D)
#undef D
  for (long it = 0; it < n; ++it) {
#define F(i) c##i = _mm512_dpbusd_epi32(c##i, a, b);
    REP16(F)
#undef F
    __asm__ volatile("" ::: "memory");
  }
#define K(i) keep(c##i);
  REP16(K)
#undef K
  return 16.0 * 64 * n;
}
#endif

#if defined(__ARM_NEON)
double fp32_fmla_128(long n) {
  volatile float seed = 1e-7f;
  const float32x4_t a = vdupq_n_f32(seed), b = vdupq_n_f32(1.0f - seed);
#define D(i) float32x4_t c##i = vdupq_n_f32(static_cast<float>(i));
  REP16(D)
#undef D
  for (long it = 0; it < n; ++it) {
#define F(i) c##i = vfmaq_f32(c##i, a, b);
    REP16(F)
#undef F
    __asm__ volatile("" ::: "memory");
  }
#define K(i) keep(c##i);
  REP16(K)
#undef K
  return 16.0 * 4 * n;
}
#endif

#if defined(__ARM_FEATURE_DOTPROD)
double int8_sdot_128(long n) {
  volatile int seed = 3;
  const int8x16_t a = vdupq_n_s8(static_cast<int8_t>(seed)), b = vdupq_n_s8(static_cast<int8_t>(seed + 1));
#define D(i) int32x4_t c##i = vdupq_n_s32(i);
  REP16(D)
#undef D
  for (long it = 0; it < n; ++it) {
#define F(i) c##i = vdotq_s32(c##i, a, b);
    REP16(F)
#undef F
    __asm__ volatile("" ::: "memory");
  }
#define K(i) keep(c##i);
  REP16(K)
#undef K
  return 16.0 * 16 * n;
}
#endif

#if defined(__ARM_FEATURE_MATMUL_INT8)
double int8_smmla_128(long n) {
  volatile int seed = 3;
  const int8x16_t a = vdupq_n_s8(static_cast<int8_t>(seed)), b = vdupq_n_s8(static_cast<int8_t>(seed + 1));
#define D(i) int32x4_t c##i = vdupq_n_s32(i);
  REP16(D)
#undef D
  for (long it = 0; it < n; ++it) {
#define F(i) c##i = vmmlaq_s32(c##i, a, b);
    REP16(F)
#undef F
    __asm__ volatile("" ::: "memory");
  }
#define K(i) keep(c##i);
  REP16(K)
#undef K
  return 16.0 * 32 * n;
}
#endif

struct Form {
  const char* name;
  const char* what;
  double (*fn)(long);
};

std::vector<Form> forms() {
  std::vector<Form> f;
#if defined(__AVX2__) && defined(__FMA__)
  f.push_back({"fp32_fma_256", "vfmadd ymm, 8 MACs", fp32_fma_256});
#endif
#if defined(__AVX512F__)
  f.push_back({"fp32_fma_512", "vfmadd zmm, 16 MACs", fp32_fma_512});
#endif
#if defined(__AVX2__)
  f.push_back({"int8_maddubs_256", "vpmaddubsw+vpmaddwd+vpaddd ymm, 32 MACs", int8_maddubs_256});
  f.push_back({"int8_sign_maddubs_256", "+vpsignb (signed x signed), 32 MACs", int8_sign_maddubs_256});
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  f.push_back({"int8_vnni_256", "vpdpbusd ymm, 32 MACs", int8_vnni_256});
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
  f.push_back({"int8_vnni_512", "vpdpbusd zmm, 64 MACs", int8_vnni_512});
#endif
#if defined(__ARM_NEON)
  f.push_back({"fp32_fmla_128", "fmla v.4s, 4 MACs", fp32_fmla_128});
#endif
#if defined(__ARM_FEATURE_DOTPROD)
  f.push_back({"int8_sdot_128", "sdot v.4s, 16 MACs", int8_sdot_128});
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
  f.push_back({"int8_smmla_128", "smmla v.4s, 32 MACs", int8_smmla_128});
#endif
  return f;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> threads = {1, physical_cores()};
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--threads=", 0) == 0) {
      threads.clear();
      size_t p = 10;
      while (p < a.size()) {
        const size_t q = a.find(',', p);
        threads.push_back(std::atoi(a.substr(p, q - p).c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    } else {
      std::fprintf(stderr, "usage: %s [--threads=1,8,16]\n", argv[0]);
      return 2;
    }
  }
  std::printf("# ffn_peak\n");
  print_system_info(stdout);
  std::printf("\n%-22s %-42s %7s %12s %12s %14s\n", "form", "instruction", "threads", "GMAC/s", "GOP/s",
              "GMAC/s/thread");
  for (const Form& f : forms()) {
    for (int t : threads) {
      set_threads(t);
      double macs = 0, s = 1e30;
      for (int rep = 0; rep < 3; ++rep) {  // best of 3 (clock ramp; unpinned threads on macOS)
        double m = 0;
        const double t0 = now_ms();
#pragma omp parallel reduction(+ : m)
        m += f.fn(kIters);
        const double dt = (now_ms() - t0) / 1000.0;
        if (dt < s) s = dt, macs = m;
      }
      std::printf("%-22s %-42s %7d %12.1f %12.1f %14.1f\n", f.name, f.what, t, macs / s / 1e9, 2 * macs / s / 1e9,
                  macs / s / 1e9 / t);
      std::fflush(stdout);
    }
  }
  return 0;
}
