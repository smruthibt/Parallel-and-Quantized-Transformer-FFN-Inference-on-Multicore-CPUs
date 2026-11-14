// ffn_accuracy: INT8 FFN accuracy on real GPT-2 layers for every quantisation configuration
// (decisions.md D-50). For each layer file and each of the 8 configurations
// (weights per_tensor | per_channel) x (activations sym | asym) x (activations per_tensor | per_token):
//
//   int8 / prefill  opt_int8 on all captured tokens at once (M = n): one activation scale per
//                   tensor covers the whole batch when agran = per_tensor.
//   int8 / decode   opt_int8 on each token alone (M = 1, n runs): every scale is per token.
//   W, W+X, W+X+H   attribution: the FP32 FFN with only those tensors quantised and dequantised
//                   (fake quantisation). W+X+H is the INT8 computation up to FP32 rounding of the
//                   accumulation; W isolates weight error, W+X adds the FFN input, +H the hidden
//                   activations. Decode attribution = prefill with per-token activation scales
//                   (the FFN is row-independent, so the two are identical).
//
// Errors are relative L2 vs the FP32 FFN (serial_fp32) and vs PyTorch's output, over all tokens,
// plus the per-token relative error distribution (median, p90, max and the worst token).
//
//   ./build/ffn_accuracy --weights=data/gpt2/layer0.ffnw,data/gpt2/layer6.ffnw --csv=acc.csv
//   --dump-dir=DIR  also writes the int8/prefill outputs (float32, [n, d_model]) for checking the
//                   Python emulation used for perplexity (scripts/perplexity.py --validate).
#include <cstdio>
#include <string>
#include <vector>

#include "ffn.h"
#include "sysinfo.h"

using namespace ffn;

namespace {

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    const size_t q = s.find(sep, p);
    std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
    if (!t.empty()) out.push_back(t);
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return out;
}

const char* wq_name(WeightGran g) { return g == WeightGran::PerTensor ? "per_tensor" : "per_channel"; }
const char* ag_name(ActGran g) { return g == ActGran::PerTensor ? "per_tensor" : "per_token"; }

std::string cfg_tag(const QuantConfig& q) {
  return std::string("w") + (q.wgran == WeightGran::PerTensor ? "T" : "C") + "_a" + (q.asym ? "asym" : "sym") + "_" +
         ag_name(q.agran);
}

struct Err {
  double rel_fp32 = 0, rel_torch = 0, max_abs = 0, tok_med = 0, tok_p90 = 0, tok_max = 0;
  int tok_argmax = 0;
};

Err errors(const float* Y, const float* Yfp32, const float* Ytorch, int n, int d) {
  Err e;
  const size_t all = static_cast<size_t>(n) * d;
  e.rel_fp32 = rel_l2(Y, Yfp32, all);
  e.rel_torch = Ytorch ? rel_l2(Y, Ytorch, all) : NAN;
  e.max_abs = max_abs_err(Y, Yfp32, all);
  std::vector<double> tok(n);
  for (int t = 0; t < n; ++t) {
    const size_t o = static_cast<size_t>(t) * d;
    tok[t] = rel_l2(Y + o, Yfp32 + o, d);
    if (tok[t] > e.tok_max) e.tok_max = tok[t], e.tok_argmax = t;
  }
  std::sort(tok.begin(), tok.end());
  e.tok_med = tok[n / 2];
  e.tok_p90 = tok[std::min(n - 1, static_cast<int>(0.9 * (n - 1) + 0.5))];
  return e;
}

// Dequantised copy of an activation matrix X [M, K] under cfg.
void fake_quant_act(const float* X, int M, int K, const QuantConfig& cfg, float* out) {
  QAct q;
  q.allocate(M, K, K);
  quantize_act(X, M, K, K, cfg, &q, true);
  for (int i = 0; i < M; ++i)
    for (int k = 0; k < K; ++k) {
      const size_t o = static_cast<size_t>(i) * K + k;
      out[o] = q.scale[i] * static_cast<float>(q.q[o] - q.zero[i]);
    }
}

// Dequantised copy of a weight matrix W [K, N] under the weight granularity.
void fake_quant_weights(const float* W, const float* bias, int K, int N, WeightGran g, Buffer<float>* out) {
  QLinear l;
  quantize_linear(W, bias, K, N, g, false, true, false, Int8Kernel::Scalar, &l);
  out->resize(static_cast<size_t>(K) * N);
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < N; ++j) {
      const size_t o = static_cast<size_t>(k) * N + j;
      (*out)[o] = l.scale[j] * static_cast<float>(l.q_kn[o]);
    }
}

// FP32 FFN with optional fake quantisation of X and H; W1/W2 given (quantised or not).
void ffn_fake(const FFNWeights& w, const float* W1, const float* W2, const float* X, int M, const QuantConfig& cfg,
              bool qx, bool qh, float* Y) {
  const int d = w.d_model, f = w.d_ff;
  Buffer<float> Xq(static_cast<size_t>(M) * d), H(static_cast<size_t>(M) * f), Hq(static_cast<size_t>(M) * f);
  const float* xin = X;
  if (qx) {
    fake_quant_act(X, M, d, cfg, Xq.data());
    xin = Xq.data();
  }
  gemm_f32_parallel(xin, d, W1, H.data(), M, d, f);
  bias_gelu_inplace(H.data(), w.b1.data(), M, f, true);
  const float* hin = H.data();
  if (qh) {
    fake_quant_act(H.data(), M, f, cfg, Hq.data());
    hin = Hq.data();
  }
  gemm_f32_parallel(hin, f, W2, Y, M, f, d);
  bias_add_inplace(Y, w.b2.data(), M, d, true);
}

// |x| statistics of a matrix: max and 99.9th percentile.
void abs_stats(const float* x, size_t n, double* mx, double* p999) {
  std::vector<float> a(n);
  for (size_t i = 0; i < n; ++i) a[i] = std::fabs(x[i]);
  std::sort(a.begin(), a.end());
  *mx = a.back();
  *p999 = a[static_cast<size_t>(0.999 * (n - 1))];
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> files;
  std::string csv_path, dump_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--weights=", 0) == 0) files = split(a.substr(10), ',');
    else if (a.rfind("--csv=", 0) == 0) csv_path = a.substr(6);
    else if (a.rfind("--dump-dir=", 0) == 0) dump_dir = a.substr(11);
    else {
      std::fprintf(stderr, "usage: %s --weights=A.ffnw[,B.ffnw...] [--csv=PATH] [--dump-dir=DIR]\n", argv[0]);
      return 2;
    }
  }
  if (files.empty()) {
    std::fprintf(stderr, "no --weights given\n");
    return 2;
  }
  normalize_omp_schedule();
  std::printf("# ffn_accuracy");
  for (int i = 1; i < argc; ++i) std::printf(" %s", argv[i]);
  std::printf("\n");
  print_system_info(stdout);

  std::FILE* csv = nullptr;
  if (!csv_path.empty()) {
    csv = std::fopen(csv_path.c_str(), "w");
    if (!csv) {
      std::fprintf(stderr, "cannot open %s\n", csv_path.c_str());
      return 1;
    }
    std::fprintf(csv,
                 "model,layer,d_model,d_ff,wq,aq,agran,mode,quantized,rel_l2_vs_fp32,rel_l2_vs_torch,max_abs_vs_fp32,"
                 "tok_rel_median,tok_rel_p90,tok_rel_max,tok_argmax\n");
  }

  std::vector<QuantConfig> cfgs;
  for (WeightGran wg : {WeightGran::PerTensor, WeightGran::PerChannel})
    for (bool asym : {false, true})
      for (ActGran ag : {ActGran::PerTensor, ActGran::PerToken}) {
        QuantConfig q;
        q.wgran = wg, q.asym = asym, q.agran = ag;
        cfgs.push_back(q);
      }

  for (const std::string& wpath : files) {
    // data/<model>/layer<L>.ffnw
    const size_t slash = wpath.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "." : wpath.substr(0, slash);
    const std::string model = dir.substr(dir.find_last_of('/') == std::string::npos ? 0 : dir.find_last_of('/') + 1);
    const std::string base = wpath.substr(slash + 1);
    const std::string layer = base.substr(5, base.find('.') - 5);
    const std::string apath = wpath.substr(0, wpath.size() - 5) + ".ffna";

    FFNWeights w;
    Buffer<float> X, Yt;
    int n = 0, ad = 0;
    std::string err;
    if (!load_ffn_weights(wpath, &w, &err) || !load_ffn_acts(apath, &X, &Yt, &n, &ad, &err)) {
      std::fprintf(stderr, "error: %s: %s\n", wpath.c_str(), err.c_str());
      return 1;
    }
    const int d = w.d_model, f = w.d_ff;
    const size_t ny = static_cast<size_t>(n) * d;

    Buffer<float> Yfp(ny), Y(ny), Hfp(static_cast<size_t>(n) * f);
    {
      FFNRunner ref(w, Variant::SerialFP32, QuantConfig{}, Int8Kernel::Auto, n);
      ref.run(X.data(), n, Yfp.data());
      gemm_f32_parallel(X.data(), d, w.W1.data(), Hfp.data(), n, d, f);
      bias_gelu_inplace(Hfp.data(), w.b1.data(), n, f, true);
    }
    double xmax, xp, hmax, hp;
    abs_stats(X.data(), ny, &xmax, &xp);
    abs_stats(Hfp.data(), static_cast<size_t>(n) * f, &hmax, &hp);
    std::printf("\n== %s layer %s (d_model=%d d_ff=%d, %d tokens)  FP32 vs PyTorch rel-L2 %.2e\n", model.c_str(),
                layer.c_str(), d, f, n, rel_l2(Yfp.data(), Yt.data(), ny));
    std::printf("   |X| max %.2f p99.9 %.2f (x%.1f)   |H| max %.2f p99.9 %.2f (x%.1f)\n", xmax, xp, xmax / xp, hmax, hp,
                hmax / hp);
    std::printf("   %-34s %-8s %-8s %11s %11s %10s %10s %10s %5s\n", "config", "mode", "quant", "relL2_fp32",
                "relL2_torch", "tok_med", "tok_p90", "tok_max", "@tok");

    auto emit = [&](const QuantConfig& q, const char* mode, const char* what, const Err& e) {
      std::printf("   %-34s %-8s %-8s %11.4e %11.4e %10.3e %10.3e %10.3e %5d\n", q.describe().c_str(), mode, what,
                  e.rel_fp32, e.rel_torch, e.tok_med, e.tok_p90, e.tok_max, e.tok_argmax);
      if (csv)
        std::fprintf(csv, "%s,%s,%d,%d,%s,%s,%s,%s,%s,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%d\n", model.c_str(),
                     layer.c_str(), d, f, wq_name(q.wgran), q.asym ? "asym" : "sym", ag_name(q.agran), mode, what,
                     e.rel_fp32, e.rel_torch, e.max_abs, e.tok_med, e.tok_p90, e.tok_max, e.tok_argmax);
    };

    for (const QuantConfig& q : cfgs) {
      FFNRunner r(w, Variant::OptINT8, q, Int8Kernel::Auto, n);
      // prefill: all tokens in one call
      r.run(X.data(), n, Y.data());
      emit(q, "prefill", "int8", errors(Y.data(), Yfp.data(), Yt.data(), n, d));
      if (!dump_dir.empty()) {
        const std::string out = dump_dir + "/" + model + "_layer" + layer + "_" + cfg_tag(q) + ".f32";
        std::FILE* fo = std::fopen(out.c_str(), "wb");
        if (!fo || std::fwrite(Y.data(), sizeof(float), ny, fo) != ny) {
          std::fprintf(stderr, "cannot write %s\n", out.c_str());
          return 1;
        }
        std::fclose(fo);
      }
      // decode: one token at a time
      for (int t = 0; t < n; ++t) r.run(X.data() + static_cast<size_t>(t) * d, 1, Y.data() + static_cast<size_t>(t) * d);
      emit(q, "decode", "int8", errors(Y.data(), Yfp.data(), Yt.data(), n, d));

      // attribution (fake quantisation in FP32)
      Buffer<float> W1q, W2q;
      fake_quant_weights(w.W1.data(), w.b1.data(), d, f, q.wgran, &W1q);
      fake_quant_weights(w.W2.data(), w.b2.data(), f, d, q.wgran, &W2q);
      QuantConfig qd = q;
      qd.agran = ActGran::PerToken;  // decode = per-token scales
      for (int mode = 0; mode < 2; ++mode) {
        const QuantConfig& qq = mode == 0 ? q : qd;
        const char* mname = mode == 0 ? "prefill" : "decode";
        ffn_fake(w, W1q.data(), W2q.data(), X.data(), n, qq, false, false, Y.data());
        emit(q, mname, "W", errors(Y.data(), Yfp.data(), Yt.data(), n, d));
        ffn_fake(w, W1q.data(), W2q.data(), X.data(), n, qq, true, false, Y.data());
        emit(q, mname, "W+X", errors(Y.data(), Yfp.data(), Yt.data(), n, d));
        ffn_fake(w, W1q.data(), W2q.data(), X.data(), n, qq, true, true, Y.data());
        emit(q, mname, "W+X+H", errors(Y.data(), Yfp.data(), Yt.data(), n, d));
      }
    }
  }
  if (csv) std::fclose(csv);
  return 0;
}
