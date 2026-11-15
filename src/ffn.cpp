#include "ffn.h"

#include <cstdio>

#include "numa_report.h"

#ifdef HAVE_OPENBLAS
#include <cblas.h>
#endif

namespace ffn {

const char* const kStageNames[kNumStages] = {"quant_x", "gemm1", "bias_gelu", "quant_h", "gemm2", "bias2"};

const char* variant_name(Variant v) {
  switch (v) {
    case Variant::SerialFP32: return "serial_fp32";
    case Variant::ParallelFP32: return "parallel_fp32";
    case Variant::MidtermFP32: return "midterm_fp32";
    case Variant::SerialINT8: return "serial_int8";
    case Variant::ParallelINT8: return "parallel_int8";
    case Variant::OptINT8: return "opt_int8";
    case Variant::OpenBLAS: return "openblas";
  }
  return "?";
}

bool parse_variant(const std::string& s, Variant* v) {
  for (Variant c : kAllVariants) {
    if (s == variant_name(c)) {
      *v = c;
      return true;
    }
  }
  return false;
}

bool variant_is_parallel(Variant v) {
  return v == Variant::ParallelFP32 || v == Variant::MidtermFP32 || v == Variant::ParallelINT8 ||
         v == Variant::OptINT8 || v == Variant::OpenBLAS;
}

bool variant_is_int8(Variant v) {
  return v == Variant::SerialINT8 || v == Variant::ParallelINT8 || v == Variant::OptINT8;
}

bool variant_available(Variant v) {
#ifdef HAVE_OPENBLAS
  (void)v;
  return true;
#else
  return v != Variant::OpenBLAS;
#endif
}

void set_blas_threads(int t) {
#ifdef HAVE_OPENBLAS
  openblas_set_num_threads(t);
#else
  (void)t;
#endif
}

std::string blas_info() {
#ifdef HAVE_OPENBLAS
  return openblas_get_config();
#else
  return "not built with OpenBLAS";
#endif
}

FFNRunner::FFNRunner(const FFNWeights& w, Variant v, const QuantConfig& qc, Int8Kernel kernel, int max_tokens,
                     bool fuse_epilogue)
    : w_(w), v_(v), qc_(qc), fuse_(fuse_epilogue), max_tokens_(max_tokens) {
  const int d = w.d_model, f = w.d_ff;
  H_.resize(static_cast<size_t>(max_tokens) * f);
  if (!variant_is_int8(v)) return;

  const bool opt = v == Variant::OptINT8;
  kernel_ = opt ? resolve_kernel(kernel) : Int8Kernel::Scalar;
  const double t0 = now_ms();
  quantize_linear(w.W1.data(), w.b1.data(), d, f, qc.wgran, qc.asym, !opt, opt, kernel_, &l1_);
  quantize_linear(w.W2.data(), w.b2.data(), f, d, qc.wgran, qc.asym, !opt, opt, kernel_, &l2_);
  prep_ms_ = now_ms() - t0;

  // Activations use the padded K so the same buffers feed both kernel families.
  qx_.allocate(max_tokens, d, packed_k(d));
  qh_.allocate(max_tokens, f, packed_k(f));
  if (!opt || !fuse_) {
    acc1_.resize(static_cast<size_t>(max_tokens) * f);
    acc2_.resize(static_cast<size_t>(max_tokens) * d);
  }
}

Epilogue FFNRunner::make_epilogue(const QAct& a, const QLinear& l, bool gelu) const {
  Epilogue e;
  e.sx = a.scale.data();
  e.zx = a.zero.data();
  e.sw = l.scale.data();
  e.colsum = l.colsum.empty() ? nullptr : l.colsum.data();
  e.bias = l.bias.data();
  e.asym = qc_.asym;
  e.gelu = gelu;
  return e;
}

void FFNRunner::report_placement(std::FILE* out, int threads, const char* when) const {
  std::fprintf(out, "# placement %s: place=%s threads=%d numa_balancing=%s transparent_hugepage=%s\n", when,
               place_name(g_weight_place), threads, read_small_file("/proc/sys/kernel/numa_balancing").c_str(),
               read_small_file("/sys/kernel/mm/transparent_hugepage/enabled").c_str());
  if (v_ == Variant::OptINT8) {
    report_packed_pages(l1_.packed, "W1 packed", threads, out);
    report_packed_pages(l2_.packed, "W2 packed", threads, out);
    print_node_hist(out, "comp1", l1_.packed.comp.data(), l1_.packed.comp.bytes());
  }
  print_node_hist(out, "scale1", l1_.scale.data(), l1_.scale.bytes());
  print_node_hist(out, "bias1", l1_.bias.data(), l1_.bias.bytes());
  print_node_hist(out, "x quantised", qx_.q.data(), qx_.q.bytes());
  print_node_hist(out, "h quantised", qh_.q.data(), qh_.q.bytes());
  print_node_hist(out, "h fp32", H_.data(), H_.bytes());
}

void FFNRunner::run(const float* X, int M, float* Y, double* stage_ms) {
  if (M > max_tokens_) {
    std::fprintf(stderr, "FFNRunner::run: M=%d exceeds max_tokens=%d\n", M, max_tokens_);
    std::abort();
  }
  const int d = w_.d_model, f = w_.d_ff;
  float* H = H_.data();
  double t[kNumStages] = {0};
  double t0 = now_ms();
  auto lap = [&](Stage s) {
    const double t1 = now_ms();
    t[s] += t1 - t0;
    t0 = t1;
  };

  switch (v_) {
    case Variant::SerialFP32:
    case Variant::ParallelFP32: {
      const bool par = v_ == Variant::ParallelFP32;
      if (par) gemm_f32_parallel(X, d, w_.W1.data(), H, M, d, f);
      else gemm_f32_serial(X, d, w_.W1.data(), H, M, d, f);
      lap(kGemm1);
      bias_gelu_inplace(H, w_.b1.data(), M, f, par);
      lap(kBiasGelu);
      if (par) gemm_f32_parallel(H, f, w_.W2.data(), Y, M, f, d);
      else gemm_f32_serial(H, f, w_.W2.data(), Y, M, f, d);
      lap(kGemm2);
      bias_add_inplace(Y, w_.b2.data(), M, d, par);
      lap(kBias2);
      break;
    }
    case Variant::MidtermFP32: {
      gemm_midterm(X, d, w_.W1.data(), f, H, f, M, d, f, g_midterm_tile, true);
      lap(kGemm1);
      bias_gelu_inplace(H, w_.b1.data(), M, f, true);
      lap(kBiasGelu);
      gemm_midterm(H, f, w_.W2.data(), d, Y, d, M, f, d, g_midterm_tile, true);
      lap(kGemm2);
      bias_add_inplace(Y, w_.b2.data(), M, d, true);
      lap(kBias2);
      break;
    }
    case Variant::OpenBLAS: {
#ifdef HAVE_OPENBLAS
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, f, d, 1.f, X, d, w_.W1.data(), f, 0.f, H, f);
      lap(kGemm1);
      bias_gelu_inplace(H, w_.b1.data(), M, f, true);
      lap(kBiasGelu);
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, d, f, 1.f, H, f, w_.W2.data(), d, 0.f, Y, d);
      lap(kGemm2);
      bias_add_inplace(Y, w_.b2.data(), M, d, true);
      lap(kBias2);
#endif
      break;
    }
    case Variant::SerialINT8:
    case Variant::ParallelINT8: {
      const bool par = v_ == Variant::ParallelINT8;
      quantize_act(X, M, d, d, qc_, &qx_, par);
      lap(kQuantX);
      if (par) gemm_s8_parallel(qx_.q.data(), qx_.ld, l1_.q_kn.data(), acc1_.data(), M, d, f);
      else gemm_s8_serial(qx_.q.data(), qx_.ld, l1_.q_kn.data(), acc1_.data(), M, d, f);
      lap(kGemm1);
      dequant_epilogue(acc1_.data(), M, f, make_epilogue(qx_, l1_, true), H, par);
      lap(kBiasGelu);
      quantize_act(H, M, f, f, qc_, &qh_, par);  // requantisation before the second layer
      lap(kQuantH);
      if (par) gemm_s8_parallel(qh_.q.data(), qh_.ld, l2_.q_kn.data(), acc2_.data(), M, f, d);
      else gemm_s8_serial(qh_.q.data(), qh_.ld, l2_.q_kn.data(), acc2_.data(), M, f, d);
      lap(kGemm2);
      dequant_epilogue(acc2_.data(), M, d, make_epilogue(qh_, l2_, false), Y, par);
      lap(kBias2);
      break;
    }
    case Variant::OptINT8: {
      quantize_act(X, M, d, d, qc_, &qx_, true);
      lap(kQuantX);
      const Epilogue e1 = make_epilogue(qx_, l1_, true);
      if (fuse_) {
        gemm_s8_packed(qx_.q.data(), qx_.ld, M, l1_.packed, nullptr, &e1, H, true);
        lap(kGemm1);
      } else {
        gemm_s8_packed(qx_.q.data(), qx_.ld, M, l1_.packed, acc1_.data(), nullptr, nullptr, true);
        lap(kGemm1);
        dequant_epilogue(acc1_.data(), M, f, e1, H, true);
        lap(kBiasGelu);
      }
      quantize_act(H, M, f, f, qc_, &qh_, true);
      lap(kQuantH);
      const Epilogue e2 = make_epilogue(qh_, l2_, false);
      if (fuse_) {
        gemm_s8_packed(qh_.q.data(), qh_.ld, M, l2_.packed, nullptr, &e2, Y, true);
        lap(kGemm2);
      } else {
        gemm_s8_packed(qh_.q.data(), qh_.ld, M, l2_.packed, acc2_.data(), nullptr, nullptr, true);
        lap(kGemm2);
        dequant_epilogue(acc2_.data(), M, d, e2, Y, true);
        lap(kBias2);
      }
      break;
    }
  }
  if (stage_ms) std::memcpy(stage_ms, t, sizeof(t));
}

MemoryReport FFNRunner::memory(int M) const {
  const size_t d = w_.d_model, f = w_.d_ff, m = M;
  MemoryReport r;
  if (!variant_is_int8(v_)) {
    r.weight_bytes = (d * f * 2) * sizeof(float);
    r.meta_bytes = (d + f) * sizeof(float);  // biases
    r.workspace_bytes = m * f * sizeof(float);  // H
    return r;
  }
  r.weight_bytes = l1_.weight_bytes() + l2_.weight_bytes();
  r.meta_bytes = l1_.scale_bytes() + l2_.scale_bytes() + l1_.bias.bytes() + l2_.bias.bytes() +
                 l1_.colsum.bytes() + l2_.colsum.bytes();
  const size_t row_meta = m * (sizeof(float) + sizeof(int32_t));  // per-row scale + zero point
  r.workspace_bytes = m * qx_.ld + m * qh_.ld + 2 * row_meta + m * f * sizeof(float);  // qx, qh, H
  if (!acc1_.empty()) r.workspace_bytes += m * (f + d) * sizeof(int32_t);              // int32 accumulators
  return r;
}

}  // namespace ffn
