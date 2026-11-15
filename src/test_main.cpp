// Unit and integration tests. Exit status is non-zero if any check fails.
//
// Invariants checked:
//  * every INT8 GEMM (basic serial/parallel, every packed SIMD kernel, both
//    decompositions, any thread count) produces bit-identical int32 results
//    -- integer accumulation is exact, so any difference is a bug;
//  * FP32 GEMMs match an FP64 reference to ~1e-6 relative error;
//  * quantisation round-trips within half a step;
//  * every FFN variant matches an FP64 reference FFN (tight for FP32, loose for INT8),
//    and INT8 FFN output does not depend on the kernel, fusion or thread count.
#include <cstdio>
#include <vector>

#include "ffn.h"
#include "sysinfo.h"

using namespace ffn;

namespace {

int g_pass = 0, g_fail = 0;

#define CHECK(cond, ...)                                    \
  do {                                                      \
    if (cond) {                                             \
      ++g_pass;                                             \
    } else {                                                \
      ++g_fail;                                             \
      std::printf("  FAIL (%s:%d): ", __FILE__, __LINE__);  \
      std::printf(__VA_ARGS__);                             \
      std::printf("\n");                                    \
    }                                                       \
  } while (0)

std::vector<int> thread_counts() {
  std::vector<int> t = {1};
#ifdef _OPENMP
  const int mx = omp_get_num_procs();
  for (int c : {2, 3, 4, 7, mx})
    if (c <= mx && c != t.back()) t.push_back(c);
#endif
  return t;
}

void fill_uniform(Rng& r, float* p, size_t n, double lo, double hi) {
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<float>(lo + (hi - lo) * r.uniform());
}

void fill_int8(Rng& r, int8_t* p, size_t n, int lo, int hi) {
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<int8_t>(lo + static_cast<int>(r.next_u64() % (hi - lo + 1)));
}

std::vector<Int8Kernel> available_kernels() {
  std::vector<Int8Kernel> k;
  for (Int8Kernel c : {Int8Kernel::Scalar, Int8Kernel::NeonDot, Int8Kernel::NeonI8mm, Int8Kernel::X86,
                       Int8Kernel::X86Avx2, Int8Kernel::X86Vnni256, Int8Kernel::X86Vnni512})
    if (kernel_available(c)) k.push_back(c);
  return k;
}

// ------------------------------------------------------------------------
// GELU (exp-based evaluation of the tanh form, D-45) against FP64, and the
// vectorised array version against the scalar function, bit for bit.
void test_gelu() {
  std::printf("[gelu]\n");
  const int n = 200001;
  std::vector<float> x(n), y(n);
  for (int i = 0; i < n; ++i) x[i] = -12.f + 24.f * static_cast<float>(i) / (n - 1);
  x[0] = -1e30f, x[1] = 1e30f, x[2] = 0.f, x[3] = -0.f, x[4] = 1e-30f, x[5] = -1e-30f;
  y = x;
  gelu_inplace(y.data(), n);
  double worst_rel = 0, worst_rel_core = 0, worst_abs = 0;
  bool same = true, finite = true;
  for (int i = 0; i < n; ++i) {
    volatile float xi = x[i];  // volatile: the scalar call below must not be vectorised
    const float s = gelu_tanh(xi);
    same &= std::memcmp(&s, &y[i], sizeof(float)) == 0;
    finite &= std::isfinite(y[i]);
    // FP64 reference in the same exact rewrite: 0.5 x (1 + tanh u) cancels to 0 in double for x < -6.
    const double xd = x[i];
    const double u = 0.7978845608028654 * (xd + 0.044715 * xd * xd * xd);
    const double ref = xd / (1.0 + std::exp(-2.0 * u));
    const double err = std::fabs(static_cast<double>(y[i]) - ref);
    // For x << 0, e^(-2u) is huge and a 1-ulp error in the float argument u (|-2u| * 6e-8) becomes
    // the same relative error of the (tiny) result -- inherent to evaluating u in float, as PyTorch
    // does. Hence a tight bound for x >= -3 and a looser one down to |gelu| = 1e-6 (x ~ -5.7).
    const double rel = std::fabs(ref) > 0 ? err / std::fabs(ref) : 0;
    if (std::fabs(ref) >= 1e-6) worst_rel = std::max(worst_rel, rel);
    if (x[i] >= -3.f) worst_rel_core = std::max(worst_rel_core, rel);
    worst_abs = std::max(worst_abs, err);
  }
  std::printf("  max rel err vs fp64 = %.3g (x >= -3), %.3g (|gelu| >= 1e-6); max abs err = %.3g (|x| <= 12)\n",
              worst_rel_core, worst_rel, worst_abs);
  CHECK(same, "vectorised gelu_inplace differs bitwise from scalar gelu_tanh");
  CHECK(finite, "gelu produced a non-finite value");
  CHECK(worst_rel_core < 1e-6, "gelu relative error %.3g for x >= -3", worst_rel_core);
  CHECK(worst_rel < 5e-6, "gelu relative error %.3g for |gelu| >= 1e-6", worst_rel);
  CHECK(worst_abs < 2e-6, "gelu absolute error %.3g", worst_abs);
}

// ------------------------------------------------------------------------
void test_fp32_gemm() {
  std::printf("[fp32 gemm]\n");
  struct Shape {
    int M, K, N, lda;
  };
  const Shape shapes[] = {{1, 8, 5, 8},     {3, 33, 64, 40},   {17, 64, 100, 64},
                          {5, 768, 96, 768}, {16, 128, 512, 128}, {33, 96, 1000, 96}};
  Rng rng(1);
  for (const Shape& s : shapes) {
    Buffer<float> A(static_cast<size_t>(s.M) * s.lda), B(static_cast<size_t>(s.K) * s.N);
    Buffer<float> C1(static_cast<size_t>(s.M) * s.N), C2(static_cast<size_t>(s.M) * s.N);
    fill_uniform(rng, A.data(), A.size(), -1, 1);
    fill_uniform(rng, B.data(), B.size(), -1, 1);
    std::vector<float> ref(static_cast<size_t>(s.M) * s.N);
    for (int i = 0; i < s.M; ++i)
      for (int j = 0; j < s.N; ++j) {
        double acc = 0;
        for (int k = 0; k < s.K; ++k)
          acc += static_cast<double>(A[static_cast<size_t>(i) * s.lda + k]) * B[static_cast<size_t>(k) * s.N + j];
        ref[static_cast<size_t>(i) * s.N + j] = static_cast<float>(acc);
      }
    gemm_f32_serial(A.data(), s.lda, B.data(), C1.data(), s.M, s.K, s.N);
    const double e1 = rel_l2(C1.data(), ref.data(), ref.size());
    CHECK(e1 < 1e-6, "serial M=%d K=%d N=%d rel_l2=%.3g", s.M, s.K, s.N, e1);
    for (Decomp d : {Decomp::Auto, Decomp::Rows, Decomp::Tiles}) {
      g_decomp = d;
      for (int t : thread_counts()) {
        set_threads(t);
        gemm_f32_parallel(A.data(), s.lda, B.data(), C2.data(), s.M, s.K, s.N);
        const double e2 = rel_l2(C2.data(), ref.data(), ref.size());
        CHECK(e2 < 1e-6, "parallel(%s,t=%d) M=%d K=%d N=%d rel_l2=%.3g", decomp_name(d), t, s.M, s.K, s.N, e2);
        // Same per-element k order as the serial kernel -> expected bit-identical.
        CHECK(std::memcmp(C1.data(), C2.data(), C1.bytes()) == 0,
              "parallel(%s,t=%d) differs bitwise from serial (M=%d K=%d N=%d), max diff %.3g", decomp_name(d), t,
              s.M, s.K, s.N, max_abs_err(C2.data(), C1.data(), C1.size()));
      }
    }
    g_decomp = Decomp::Auto;

    // Adapted midterm kernel: k visited in order per element from C = 0, every
    // multiply-add fused -> bit-identical to the serial i-k-j kernel (D-24).
    for (int tile : {16, 48, 64, 256}) {
      for (int t : thread_counts()) {
        set_threads(t);
        std::memset(C2.data(), 0xff, C2.bytes());  // garbage (NaNs): zero_c must clear it
        gemm_midterm(A.data(), s.lda, B.data(), s.N, C2.data(), s.N, s.M, s.K, s.N, tile, true);
        CHECK(std::memcmp(C1.data(), C2.data(), C1.bytes()) == 0,
              "midterm(tile=%d,t=%d) differs bitwise from serial (M=%d K=%d N=%d), max diff %.3g", tile, t, s.M, s.K,
              s.N, max_abs_err(C2.data(), C1.data(), C1.size()));
        // Accumulate mode (the midterm contract): a second call must give 2*A*B.
        gemm_midterm(A.data(), s.lda, B.data(), s.N, C2.data(), s.N, s.M, s.K, s.N, tile, false);
        std::vector<float> twice(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) twice[i] = 2.f * ref[i];
        const double e = rel_l2(C2.data(), twice.data(), twice.size());
        CHECK(e < 1e-6, "midterm accumulate (tile=%d,t=%d) M=%d K=%d N=%d rel_l2=%.3g", tile, t, s.M, s.K, s.N, e);
      }
    }
  }
}

// ------------------------------------------------------------------------
// pack_b with first-touch placement must produce the same bytes as the default (D-60).
void test_pack_place() {
  std::printf("[pack place] block vs main packing\n");
  Rng rng(5);
  const int shapes[][2] = {{96, 13}, {200, 77}, {768, 192}, {64, 129}, {32, 3}};
  for (const auto& sh : shapes) {
    const int K = sh[0], N = sh[1];
    Buffer<int8_t> B(static_cast<size_t>(K) * N);
    fill_int8(rng, B.data(), B.size(), -127, 127);
    for (Int8Kernel k : available_kernels()) {
      g_weight_place = WeightPlace::Main;
      PackedB ref;
      pack_b(B.data(), K, N, k, &ref);
      for (int t : thread_counts()) for (bool bt : {false, true}) {
        set_threads(t);
        g_weight_place = bt ? WeightPlace::BlockThp : WeightPlace::Block;
        PackedB P;
        pack_b(B.data(), K, N, k, &P);
        g_weight_place = WeightPlace::Main;
        CHECK(P.data.size() == ref.data.size() && std::memcmp(P.data.data(), ref.data.data(), ref.data.bytes()) == 0,
              "block-packed bytes %s t=%d K=%d N=%d", kernel_name(k), t, K, N);
        CHECK(P.comp.size() == ref.comp.size() &&
                  (ref.comp.empty() || std::memcmp(P.comp.data(), ref.comp.data(), ref.comp.bytes()) == 0),
              "block-packed comp %s t=%d K=%d N=%d", kernel_name(k), t, K, N);
      }
    }
  }
}

void test_int8_gemm() {
  std::printf("[int8 gemm] kernels:");
  for (Int8Kernel k : available_kernels()) std::printf(" %s", kernel_name(k));
  std::printf("\n");
  struct Shape {
    int M, K, N;
  };
  const Shape shapes[] = {{1, 32, 4},   {3, 64, 8},     {5, 96, 13},  {17, 128, 100},
                          {4, 768, 64}, {33, 200, 77},  {64, 3072, 48}, {2, 7, 3},
                          {9, 96, 200}, {6, 64, 129}};  // several 64-column panels + edges (D-46)
  Rng rng(2);
  for (const Shape& s : shapes) {
    const int lda = packed_k(s.K);
    Buffer<int8_t> A(static_cast<size_t>(s.M) * lda), B(static_cast<size_t>(s.K) * s.N);
    for (int i = 0; i < s.M; ++i) fill_int8(rng, A.data() + static_cast<size_t>(i) * lda, s.K, -128, 127);
    fill_int8(rng, B.data(), B.size(), -127, 127);
    std::vector<int32_t> ref(static_cast<size_t>(s.M) * s.N);
    for (int i = 0; i < s.M; ++i)
      for (int j = 0; j < s.N; ++j) {
        int64_t acc = 0;
        for (int k = 0; k < s.K; ++k) acc += A[static_cast<size_t>(i) * lda + k] * B[static_cast<size_t>(k) * s.N + j];
        ref[static_cast<size_t>(i) * s.N + j] = static_cast<int32_t>(acc);
      }
    const size_t cbytes = ref.size() * sizeof(int32_t);
    Buffer<int32_t> C(ref.size());

    gemm_s8_serial(A.data(), lda, B.data(), C.data(), s.M, s.K, s.N);
    CHECK(std::memcmp(C.data(), ref.data(), cbytes) == 0, "basic serial M=%d K=%d N=%d", s.M, s.K, s.N);
    for (Decomp d : {Decomp::Auto, Decomp::Rows, Decomp::Tiles}) {
      g_decomp = d;
      for (int t : thread_counts()) {
        set_threads(t);
        std::memset(C.data(), 0, cbytes);
        gemm_s8_parallel(A.data(), lda, B.data(), C.data(), s.M, s.K, s.N);
        CHECK(std::memcmp(C.data(), ref.data(), cbytes) == 0, "basic parallel(%s,t=%d) M=%d K=%d N=%d",
              decomp_name(d), t, s.M, s.K, s.N);
      }
      for (Int8Kernel k : available_kernels()) {
        PackedB P;
        pack_b(B.data(), s.K, s.N, k, &P);
        for (int t : thread_counts()) {
          set_threads(t);
          for (bool par : {false, true}) {
            std::memset(C.data(), 0, cbytes);
            gemm_s8_packed(A.data(), lda, s.M, P, C.data(), nullptr, nullptr, par);
            CHECK(std::memcmp(C.data(), ref.data(), cbytes) == 0, "packed %s (%s,t=%d,par=%d) M=%d K=%d N=%d",
                  kernel_name(k), decomp_name(d), t, par, s.M, s.K, s.N);
          }
        }
      }
    }
    g_decomp = Decomp::Auto;
  }
}

// ------------------------------------------------------------------------
void test_quant() {
  std::printf("[quantisation]\n");
  const int M = 7, K = 100;
  Rng rng(3);
  Buffer<float> X(static_cast<size_t>(M) * K);
  for (size_t i = 0; i < X.size(); ++i) X[i] = static_cast<float>(3.0 * rng.normal() + 0.5);
  X[13] = 25.f;  // an outlier, as in real GPT-2 activations
  for (bool asym : {false, true}) {
    for (ActGran g : {ActGran::PerTensor, ActGran::PerToken}) {
      QuantConfig qc;
      qc.asym = asym;
      qc.agran = g;
      QAct a, b;
      a.allocate(M, K, packed_k(K));
      b.allocate(M, K, packed_k(K));
      quantize_act(X.data(), M, K, K, qc, &a, false);
      set_threads(4);
      quantize_act(X.data(), M, K, K, qc, &b, true);
      CHECK(std::memcmp(a.q.data(), b.q.data(), a.q.bytes()) == 0, "%s: serial vs parallel quantisation differ",
            qc.describe().c_str());
      double worst = 0;
      bool range_ok = true, pad_ok = true;
      for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
          const int q = a.q[static_cast<size_t>(i) * a.ld + k];
          const double deq = a.scale[i] * (q - a.zero[i]);
          worst = std::max(worst, std::fabs(deq - X[static_cast<size_t>(i) * K + k]) / a.scale[i]);
          range_ok &= q >= (asym ? -128 : -127) && q <= 127;
        }
        for (int k = K; k < a.ld; ++k) pad_ok &= a.q[static_cast<size_t>(i) * a.ld + k] == 0;
      }
      CHECK(worst <= 0.5 + 1e-3, "%s: round-trip error %.4f steps (> 0.5)", qc.describe().c_str(), worst);
      CHECK(range_ok, "%s: quantised value out of range", qc.describe().c_str());
      CHECK(pad_ok, "%s: K padding not zero", qc.describe().c_str());
    }
  }
  // Weights.
  const int Kw = 64, Nw = 40;
  Buffer<float> W(static_cast<size_t>(Kw) * Nw), bias(Nw);
  for (size_t i = 0; i < W.size(); ++i) W[i] = static_cast<float>(0.02 * rng.normal() * (1 + (i % Nw) % 5));
  for (WeightGran g : {WeightGran::PerTensor, WeightGran::PerChannel}) {
    QLinear l;
    quantize_linear(W.data(), bias.data(), Kw, Nw, g, true, true, false, Int8Kernel::Scalar, &l);
    double worst = 0;
    bool colsum_ok = true;
    for (int j = 0; j < Nw; ++j) {
      int32_t cs = 0;
      for (int k = 0; k < Kw; ++k) {
        const int q = l.q_kn[static_cast<size_t>(k) * Nw + j];
        cs += q;
        worst = std::max(worst, std::fabs(static_cast<double>(l.scale[j]) * q - W[static_cast<size_t>(k) * Nw + j]) /
                                    l.scale[j]);
      }
      colsum_ok &= cs == l.colsum[j];
    }
    CHECK(worst <= 0.5 + 1e-3, "weights %s: round-trip error %.4f steps",
          g == WeightGran::PerTensor ? "per_tensor" : "per_channel", worst);
    CHECK(colsum_ok, "weights: column sums wrong");
    if (g == WeightGran::PerTensor) {
      bool same = true;
      for (int j = 1; j < Nw; ++j) same &= l.scale[j] == l.scale[0];
      CHECK(same, "per-tensor scales differ between columns");
    }
  }
}

// ------------------------------------------------------------------------
void reference_ffn(const FFNWeights& w, const float* X, int M, std::vector<float>* Y) {
  const int d = w.d_model, f = w.d_ff;
  std::vector<double> H(static_cast<size_t>(M) * f);
  Y->assign(static_cast<size_t>(M) * d, 0.f);
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < f; ++j) {
      double acc = w.b1[j];
      for (int k = 0; k < d; ++k) acc += static_cast<double>(X[static_cast<size_t>(i) * d + k]) * w.W1[static_cast<size_t>(k) * f + j];
      H[static_cast<size_t>(i) * f + j] = 0.5 * acc * (1.0 + std::tanh(0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)));
    }
    for (int j = 0; j < d; ++j) {
      double acc = w.b2[j];
      for (int k = 0; k < f; ++k) acc += H[static_cast<size_t>(i) * f + k] * w.W2[static_cast<size_t>(k) * d + j];
      (*Y)[static_cast<size_t>(i) * d + j] = static_cast<float>(acc);
    }
  }
}

std::vector<QuantConfig> quant_configs() {
  std::vector<QuantConfig> v;
  for (WeightGran wg : {WeightGran::PerTensor, WeightGran::PerChannel})
    for (bool asym : {false, true})
      for (ActGran ag : {ActGran::PerTensor, ActGran::PerToken}) {
        QuantConfig q;
        q.wgran = wg;
        q.asym = asym;
        q.agran = ag;
        v.push_back(q);
      }
  return v;
}

void test_ffn() {
  struct Dims {
    int d, f;
  };
  const int Mmax = 19;
  for (Dims dims : {Dims{64, 256}, Dims{72, 200}}) {
    std::printf("[ffn d_model=%d d_ff=%d]\n", dims.d, dims.f);
    FFNWeights w;
    synthetic_weights(dims.d, dims.f, 11, &w);
    // Scale W1 so pre-activations span the non-linear part of GELU.
    for (size_t i = 0; i < w.W1.size(); ++i) w.W1[i] *= 10.f;
    Buffer<float> X;
    synthetic_acts(Mmax, dims.d, 12, &X);
    std::vector<float> ref;
    reference_ffn(w, X.data(), Mmax, &ref);
    Buffer<float> Y(static_cast<size_t>(Mmax) * dims.d), Y2(static_cast<size_t>(Mmax) * dims.d);

    for (Variant v : kAllVariants) {
      if (!variant_available(v) || variant_is_int8(v)) continue;
      FFNRunner r(w, v, QuantConfig{}, Int8Kernel::Auto, Mmax);
      for (int t : thread_counts()) {
        set_threads(t);
        set_blas_threads(t);
        for (int M : {1, 4, Mmax}) {
          r.run(X.data(), M, Y.data());
          const double e = rel_l2(Y.data(), ref.data(), static_cast<size_t>(M) * dims.d);
          CHECK(e < 1e-5, "%s t=%d M=%d rel_l2=%.3g", variant_name(v), t, M, e);
        }
      }
    }

    for (const QuantConfig& qc : quant_configs()) {
      // The basic parallel INT8 pipeline at 1 thread is the reference every
      // other INT8 configuration must reproduce.
      set_threads(1);
      FFNRunner base(w, Variant::ParallelINT8, qc, Int8Kernel::Auto, Mmax);
      base.run(X.data(), Mmax, Y.data());
      const double e = rel_l2(Y.data(), ref.data(), Y.size());
      CHECK(e < 0.05, "parallel_int8 %s rel_l2 vs fp64 = %.3g", qc.describe().c_str(), e);
      std::printf("  %-34s rel_l2 vs fp64 = %.3e\n", qc.describe().c_str(), e);

      FFNRunner ser(w, Variant::SerialINT8, qc, Int8Kernel::Auto, Mmax);
      ser.run(X.data(), Mmax, Y2.data());
      CHECK(std::memcmp(Y.data(), Y2.data(), Y.bytes()) == 0, "serial_int8 != parallel_int8 (%s), max diff %.3g",
            qc.describe().c_str(), max_abs_err(Y2.data(), Y.data(), Y.size()));

      for (Int8Kernel k : available_kernels()) {
        for (bool fuse : {true, false}) {
          FFNRunner opt(w, Variant::OptINT8, qc, k, Mmax, fuse);
          for (int t : thread_counts()) {
            set_threads(t);
            opt.run(X.data(), Mmax, Y2.data());
            const double d = max_abs_err(Y2.data(), Y.data(), Y.size());
            CHECK(d == 0.0, "opt_int8 %s fuse=%d t=%d differs from basic INT8 (%s): max diff %.3g", kernel_name(k),
                  fuse, t, qc.describe().c_str(), d);
          }
        }
      }
      for (int t : thread_counts()) {
        set_threads(t);
        base.run(X.data(), Mmax, Y2.data());
        CHECK(std::memcmp(Y.data(), Y2.data(), Y.bytes()) == 0, "parallel_int8 t=%d differs from t=1 (%s)", t,
              qc.describe().c_str());
      }
    }
  }
}

// ------------------------------------------------------------------------
// End-to-end check on real GPT-2 data when it has been exported.
void test_real_data() {
  const std::string wpath = "data/gpt2/layer0.ffnw", apath = "data/gpt2/layer0.ffna";
  FFNWeights w;
  std::string err;
  if (!load_ffn_weights(wpath, &w, &err)) {
    std::printf("[gpt2 layer0] skipped (%s)\n", err.c_str());
    return;
  }
  Buffer<float> X, Yref;
  int n = 0, d = 0;
  if (!load_ffn_acts(apath, &X, &Yref, &n, &d, &err)) {
    std::printf("[gpt2 layer0] skipped (%s)\n", err.c_str());
    return;
  }
  std::printf("[gpt2 layer0] d_model=%d d_ff=%d tokens=%d\n", w.d_model, w.d_ff, n);
  CHECK(d == w.d_model, "activation width %d != d_model %d", d, w.d_model);
  const int M = std::min(n, 16);
  Buffer<float> Y(static_cast<size_t>(M) * d);
  set_threads(max_threads());
  for (Variant v : kAllVariants) {
    if (!variant_available(v)) continue;
    FFNRunner r(w, v, QuantConfig{}, Int8Kernel::Auto, M);
    r.run(X.data(), M, Y.data());
    const double e = rel_l2(Y.data(), Yref.data(), static_cast<size_t>(M) * d);
    std::printf("  %-14s rel_l2 vs PyTorch = %.3e\n", variant_name(v), e);
    CHECK(e < (variant_is_int8(v) ? 0.25 : 1e-5), "%s vs PyTorch rel_l2=%.3g", variant_name(v), e);
  }
}

}  // namespace

int main() {
  normalize_omp_schedule();
  g_par_threshold = 1;  // force the parallel code paths even on tiny test sizes
  std::printf("ffn_test -- threads tested:");
  for (int t : thread_counts()) std::printf(" %d", t);
  std::printf("\n");
  test_gelu();
  test_fp32_gemm();
  test_int8_gemm();
  test_pack_place();
  test_quant();
  test_ffn();
  test_real_data();
  std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
