// Shared utilities: aligned buffers, timing, OpenMP helpers, deterministic RNG.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ffn {

// 128 B covers the cache line on both x86 (64 B) and Apple M-series (128 B),
// so buffers never share a line with another allocation.
constexpr size_t kAlign = 128;

inline size_t round_up(size_t x, size_t m) { return (x + m - 1) / m * m; }
inline int round_up_int(int x, int m) { return (x + m - 1) / m * m; }
inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Owning, 128-byte-aligned, zero-initialised array. Padding beyond size() up to
// the next 128-byte boundary is also zeroed.
template <class T>
class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(size_t n) { resize(n); }

  void resize(size_t n) {
    resize_uninit(n);
    std::memset(ptr_.get(), 0, round_up(std::max<size_t>(n * sizeof(T), 1), kAlign));
  }

  // Allocates without touching the memory, so no page is placed yet (Linux places a page on the
  // NUMA node of the thread that first writes it). The caller must write every byte, padding
  // included, before reading (used by pack_b with WeightPlace::Block, D-60).
  void resize_uninit(size_t n) {
    n_ = n;
    const size_t bytes = round_up(std::max<size_t>(n * sizeof(T), 1), kAlign);
    void* p = nullptr;
    if (posix_memalign(&p, kAlign, bytes) != 0 || p == nullptr) throw std::bad_alloc();
    ptr_.reset(static_cast<T*>(p));
  }

  T* data() { return ptr_.get(); }
  const T* data() const { return ptr_.get(); }
  size_t size() const { return n_; }
  size_t bytes() const { return n_ * sizeof(T); }
  bool empty() const { return n_ == 0; }
  T& operator[](size_t i) { return ptr_.get()[i]; }
  const T& operator[](size_t i) const { return ptr_.get()[i]; }

 private:
  struct Free {
    void operator()(T* p) const { std::free(p); }
  };
  std::unique_ptr<T, Free> ptr_;
  size_t n_ = 0;
};

inline double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline int max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

inline void set_threads(int t) {
#ifdef _OPENMP
  omp_set_num_threads(t);
#else
  (void)t;
#endif
}

// Element-wise stages (bias/GELU, quantisation, dequantisation) only fork
// threads when they have at least this many elements; below it the OpenMP
// fork/join cost exceeds the work. Settable from the CLI (--par-threshold).
extern long g_par_threshold;

// Deterministic, platform-independent RNG. std::normal_distribution differs
// between libstdc++ and libc++, which would make "fixed" synthetic inputs differ
// between a Mac and ARC.
class Rng {
 public:
  explicit Rng(uint64_t seed) : s_(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next_u64() {  // splitmix64
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }  // [0,1)
  double normal() {  // Box-Muller
    if (has_spare_) {
      has_spare_ = false;
      return spare_;
    }
    double u1 = uniform(), u2 = uniform();
    if (u1 < 1e-300) u1 = 1e-300;
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double th = 6.283185307179586 * u2;
    spare_ = r * std::sin(th);
    has_spare_ = true;
    return r * std::cos(th);
  }

 private:
  uint64_t s_;
  double spare_ = 0.0;
  bool has_spare_ = false;
};

// GPT-2's activation ("gelu_new" in HuggingFace), the tanh approximation
//   0.5 x (1 + tanh(u)),  u = sqrt(2/pi) (x + 0.044715 x^3),
// evaluated through the identity 0.5 (1 + tanh(u)) = 1 / (1 + e^(-2u)), so it needs one exp and one
// division and no libm call: loops over it vectorise (decisions.md D-45). e^y is the Cephes expf
// scheme (y = n ln2 + r, degree-6 polynomial for e^r, 2^n built in the exponent bits), with y
// clamped to [-87, 88] so 2^n stays a normal float; relative error of the result is a few ulp.
//
// Every multiply-add is written as an explicit std::fma and no other multiply feeds an add, so
// -ffp-contract has nothing left to fuse: the vectorised loop body and its scalar remainder compute
// bit-identical results, which the INT8 tests rely on (fused vs unfused epilogue, any thread count).
inline float gelu_tanh(float x) {
  const float inner = std::fma(0.044715f * x, x * x, x);  // x + 0.044715 x^3
  float y = -1.5957691216057308f * inner;                  // -2u = -2 sqrt(2/pi) inner
  y = y < -87.0f ? -87.0f : y;
  y = y > 88.0f ? 88.0f : y;
  const float kMagic = 12582912.0f;                        // 1.5 * 2^23: adding it rounds to an integer
  const float t = std::fma(y, 1.44269504088896341f, kMagic);
  const float n = t - kMagic;                              // n = round(y / ln 2)
  float r = std::fma(n, -0.693359375f, y);                 // r = y - n ln 2 (ln 2 in two parts)
  r = std::fma(n, 2.12194440e-4f, r);
  float p = 1.9875691500e-4f;
  p = std::fma(p, r, 1.3981999507e-3f);
  p = std::fma(p, r, 8.3334519073e-3f);
  p = std::fma(p, r, 4.1665795894e-2f);
  p = std::fma(p, r, 1.6666665459e-1f);
  p = std::fma(p, r, 5.0000001201e-1f);
  p = std::fma(p, r * r, r) + 1.0f;                        // e^r
  int32_t tb;
  std::memcpy(&tb, &t, sizeof(tb));                        // low mantissa bits of t hold n
  const uint32_t eb = (static_cast<uint32_t>(tb - 0x4B400000) + 127u) << 23;
  float two_n;
  std::memcpy(&two_n, &eb, sizeof(two_n));                 // 2^n
  return x / std::fma(p, two_n, 1.0f);                     // x / (1 + e^(-2u))
}

// x[0..n) = gelu_tanh(x[0..n)), vectorised by the compiler.
inline void gelu_inplace(float* __restrict x, int n) {
  for (int j = 0; j < n; ++j) x[j] = gelu_tanh(x[j]);
}

}  // namespace ffn
