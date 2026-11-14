#include "quant.h"

#include <cfloat>

namespace ffn {

long g_par_threshold = 8192;

namespace {

constexpr int kColChunk = 256;  // column chunk for element-wise passes (lets M = 1 run in parallel)

inline bool go_parallel(bool parallel, long elems) { return parallel && elems >= g_par_threshold; }

inline int8_t quant_one(float x, float inv_s, int32_t z, int32_t lo, int32_t hi) {
  int32_t q = static_cast<int32_t>(std::nearbyint(x * inv_s)) + z;
  q = q < lo ? lo : (q > hi ? hi : q);
  return static_cast<int8_t>(q);
}

void sym_params(float amax, float* s, int32_t* z) {
  *s = amax > 0.f ? amax / 127.f : 1.f;
  *z = 0;
}

// Range scans (D-45). Float min/max reductions do not vectorise without -ffast-math (NaN rules),
// so they run on the bit patterns as integers: for |x| the bits without the sign are ordered like
// the values; for signed x, flipping the 31 low bits of negative numbers makes signed-int order
// equal float order (the map is its own inverse). Exact for any data without NaNs, any order.
inline int32_t float_bits(float f) {
  int32_t b;
  std::memcpy(&b, &f, sizeof(b));
  return b;
}
inline float bits_float(int32_t b) {
  float f;
  std::memcpy(&f, &b, sizeof(f));
  return f;
}
inline int32_t ordered(int32_t b) { return b ^ ((b >> 31) & 0x7FFFFFFF); }

inline float absmax_of(const float* __restrict x, int K) {
  int32_t m = 0;
  for (int k = 0; k < K; ++k) {
    const int32_t b = float_bits(x[k]) & 0x7FFFFFFF;
    m = b > m ? b : m;
  }
  return bits_float(m);
}

inline void minmax_of(const float* __restrict x, int K, float* mn_out, float* mx_out) {
  int32_t mn = ordered(float_bits(FLT_MAX)), mx = ordered(float_bits(-FLT_MAX));
  for (int k = 0; k < K; ++k) {
    const int32_t o = ordered(float_bits(x[k]));
    mn = o < mn ? o : mn;
    mx = o > mx ? o : mx;
  }
  *mn_out = bits_float(ordered(mn));
  *mx_out = bits_float(ordered(mx));
}

void asym_params(float mn, float mx, float* s, int32_t* z) {
  mn = std::min(mn, 0.f);  // range must contain 0 so that 0 is exactly representable
  mx = std::max(mx, 0.f);
  *s = mx > mn ? (mx - mn) / 255.f : 1.f;
  long zz = std::lround(-128.0 - static_cast<double>(mn) / *s);
  *z = static_cast<int32_t>(std::min(127L, std::max(-128L, zz)));
}

}  // namespace

std::string QuantConfig::describe() const {
  std::string s = "w:";
  s += wgran == WeightGran::PerTensor ? "per_tensor" : "per_channel";
  s += " a:";
  s += asym ? "asym/" : "sym/";
  s += agran == ActGran::PerTensor ? "per_tensor" : "per_token";
  return s;
}

bool parse_wgran(const std::string& s, WeightGran* g) {
  if (s == "per_tensor") *g = WeightGran::PerTensor;
  else if (s == "per_channel") *g = WeightGran::PerChannel;
  else return false;
  return true;
}

bool parse_agran(const std::string& s, ActGran* g) {
  if (s == "per_tensor") *g = ActGran::PerTensor;
  else if (s == "per_token") *g = ActGran::PerToken;
  else return false;
  return true;
}

void quantize_linear(const float* W, const float* bias, int K, int N, WeightGran gran, bool asym_act,
                     bool want_basic, bool want_packed, Int8Kernel kernel, QLinear* out) {
  out->K = K;
  out->N = N;
  out->gran = gran;
  out->scale.resize(N);
  out->bias.resize(N);
  std::memcpy(out->bias.data(), bias, sizeof(float) * N);

  // Scales: per output column, or one for the whole tensor.
  std::vector<float> amax(N, 0.f);
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < N; ++j) amax[j] = std::max(amax[j], std::fabs(W[static_cast<size_t>(k) * N + j]));
  if (gran == WeightGran::PerTensor) {
    const float m = *std::max_element(amax.begin(), amax.end());
    std::fill(amax.begin(), amax.end(), m);
  }
  for (int j = 0; j < N; ++j) out->scale[j] = amax[j] > 0.f ? amax[j] / 127.f : 1.f;

  Buffer<int8_t> q(static_cast<size_t>(K) * N);
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < N; ++j)
      q[static_cast<size_t>(k) * N + j] = quant_one(W[static_cast<size_t>(k) * N + j], 1.f / out->scale[j], 0, -127, 127);

  if (asym_act) {
    out->colsum.resize(N);
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < N; ++j) out->colsum[j] += q[static_cast<size_t>(k) * N + j];
  }
  if (want_packed) pack_b(q.data(), K, N, kernel, &out->packed);
  if (want_basic) out->q_kn = std::move(q);
}

void QAct::allocate(int max_rows, int K_, int ld_) {
  M = 0;
  K = K_;
  ld = ld_;
  q.resize(static_cast<size_t>(max_rows) * ld_);
  scale.resize(max_rows);
  zero.resize(max_rows);
}

void quantize_act(const float* X, int M, int K, int ldx, const QuantConfig& cfg, QAct* out, bool parallel) {
  out->M = M;
  float* sc = out->scale.data();
  int32_t* zp = out->zero.data();
  const long elems = static_cast<long>(M) * K;
  [[maybe_unused]] const bool par = go_parallel(parallel, elems);

  // 1) ranges -> scale / zero point
  if (cfg.agran == ActGran::PerToken) {
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < M; ++i) {
      const float* x = X + static_cast<size_t>(i) * ldx;
      if (cfg.asym) {
        float mn, mx;
        minmax_of(x, K, &mn, &mx);
        asym_params(mn, mx, &sc[i], &zp[i]);
      } else {
        sym_params(absmax_of(x, K), &sc[i], &zp[i]);
      }
    }
  } else {
    float mn = FLT_MAX, mx = -FLT_MAX;
#pragma omp parallel for schedule(static) reduction(min : mn) reduction(max : mx) if (par)
    for (int i = 0; i < M; ++i) {
      float lmn, lmx;
      minmax_of(X + static_cast<size_t>(i) * ldx, K, &lmn, &lmx);
      mn = std::min(mn, lmn);
      mx = std::max(mx, lmx);
    }
    float s;
    int32_t z;
    if (cfg.asym) asym_params(mn, mx, &s, &z);
    else sym_params(std::max(std::fabs(mn), std::fabs(mx)), &s, &z);
    for (int i = 0; i < M; ++i) {
      sc[i] = s;
      zp[i] = z;
    }
  }

  // 2) quantise. Symmetric clamps to [-127, 127] so negation never overflows
  // (required by the x86 sign trick); asymmetric uses the full int8 range.
  const int32_t lo = cfg.asym ? -128 : -127;
  const int nchunks = ceil_div(K, kColChunk);
  const int ld = out->ld;
  int8_t* Q = out->q.data();
#pragma omp parallel for collapse(2) schedule(static) if (par)
  for (int i = 0; i < M; ++i) {
    for (int c = 0; c < nchunks; ++c) {
      const float* x = X + static_cast<size_t>(i) * ldx;
      int8_t* q = Q + static_cast<size_t>(i) * ld;
      const float inv = 1.f / sc[i];
      const int32_t z = zp[i];
      const int k1 = std::min(K, (c + 1) * kColChunk);
      for (int k = c * kColChunk; k < k1; ++k) q[k] = quant_one(x[k], inv, z, lo, 127);
    }
  }
}

void bias_gelu_inplace(float* H, const float* bias, int M, int N, [[maybe_unused]] bool parallel) {
  const int nchunks = ceil_div(N, kColChunk);
#pragma omp parallel for collapse(2) schedule(static) if (go_parallel(parallel, static_cast<long>(M) * N))
  for (int i = 0; i < M; ++i) {
    for (int c = 0; c < nchunks; ++c) {
      float* h = H + static_cast<size_t>(i) * N;
      const int j1 = std::min(N, (c + 1) * kColChunk);
      const int j0 = c * kColChunk;
      for (int j = j0; j < j1; ++j) h[j] += bias[j];
      gelu_inplace(h + j0, j1 - j0);
    }
  }
}

void bias_add_inplace(float* Y, const float* bias, int M, int N, [[maybe_unused]] bool parallel) {
  const int nchunks = ceil_div(N, kColChunk);
#pragma omp parallel for collapse(2) schedule(static) if (go_parallel(parallel, static_cast<long>(M) * N))
  for (int i = 0; i < M; ++i) {
    for (int c = 0; c < nchunks; ++c) {
      float* y = Y + static_cast<size_t>(i) * N;
      const int j1 = std::min(N, (c + 1) * kColChunk);
      for (int j = c * kColChunk; j < j1; ++j) y[j] += bias[j];
    }
  }
}

void dequant_epilogue(const int32_t* acc, int M, int N, const Epilogue& e, float* out,
                      [[maybe_unused]] bool parallel) {
  const int nchunks = ceil_div(N, kColChunk);
#pragma omp parallel for collapse(2) schedule(static) if (go_parallel(parallel, static_cast<long>(M) * N))
  for (int i = 0; i < M; ++i) {
    for (int c = 0; c < nchunks; ++c) {
      const int j0 = c * kColChunk, j1 = std::min(N, (c + 1) * kColChunk);
      const size_t row = static_cast<size_t>(i) * N;
      e.apply_row(acc + row + j0, i, j0, j1 - j0, out + row + j0);
    }
  }
}

}  // namespace ffn
