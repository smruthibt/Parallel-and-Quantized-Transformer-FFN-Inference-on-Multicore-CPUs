// GPT-2 feed-forward block:  Y = GELU(X W1 + b1) W2 + b2
// X: [M, d_model], W1: [d_model, d_ff], W2: [d_ff, d_model]   (row-major)
#pragma once

#include <string>

#include "common.h"
#include "gemm.h"
#include "quant.h"

namespace ffn {

struct FFNWeights {
  int d_model = 0, d_ff = 0;
  Buffer<float> W1, b1, W2, b2;
};

// ---------------------------------------------------------------- I/O -----
// File formats are documented in scripts/export_gpt2.py.
bool load_ffn_weights(const std::string& path, FFNWeights* w, std::string* err);
bool load_ffn_acts(const std::string& path, Buffer<float>* X, Buffer<float>* Yref, int* n_tokens, int* d_model,
                   std::string* err);
void synthetic_weights(int d_model, int d_ff, uint64_t seed, FFNWeights* w);  // N(0, 0.02), like GPT-2 init
void synthetic_acts(int n_tokens, int d_model, uint64_t seed, Buffer<float>* X);  // N(0, 1)

// ----------------------------------------------------------- variants -----
enum class Variant { SerialFP32, ParallelFP32, MidtermFP32, SerialINT8, ParallelINT8, OptINT8, OpenBLAS };
inline constexpr Variant kAllVariants[] = {Variant::SerialFP32,   Variant::ParallelFP32, Variant::MidtermFP32,
                                           Variant::SerialINT8,   Variant::ParallelINT8, Variant::OptINT8,
                                           Variant::OpenBLAS};
const char* variant_name(Variant v);
bool parse_variant(const std::string& s, Variant* v);
bool variant_is_parallel(Variant v);
bool variant_is_int8(Variant v);
bool variant_available(Variant v);  // OpenBLAS only when built with it

// Timed stages. For FP32 pipelines QuantX/QuantH are unused. For INT8,
// BiasGelu = dequantise + bias + GELU and Bias2 = dequantise + bias; with the
// fused epilogue (opt_int8 default) they are folded into Gemm1/Gemm2.
enum Stage { kQuantX, kGemm1, kBiasGelu, kQuantH, kGemm2, kBias2, kNumStages };
extern const char* const kStageNames[kNumStages];

struct MemoryReport {
  size_t weight_bytes = 0;     // weight matrices as stored for this variant
  size_t meta_bytes = 0;       // biases, quantisation scales, column sums
  size_t workspace_bytes = 0;  // intermediate buffers needed for M tokens
};

// BLAS thread control (no-op without OpenBLAS).
void set_blas_threads(int t);
std::string blas_info();

class FFNRunner {
 public:
  // `w` must outlive the runner (FP32 variants use it directly).
  FFNRunner(const FFNWeights& w, Variant v, const QuantConfig& qc, Int8Kernel kernel, int max_tokens,
            bool fuse_epilogue = true);

  // Runs the FFN on M <= max_tokens rows. stage_ms (optional) receives
  // kNumStages per-stage wall times in milliseconds.
  void run(const float* X, int M, float* Y, double* stage_ms = nullptr);

  double prep_ms() const { return prep_ms_; }  // one-time weight quantisation / packing
  MemoryReport memory(int M) const;
  // Page-level NUMA placement of the weights (opt_int8: per column block) and of the small arrays, with the kernel's
  // numa_balancing and transparent-huge-page settings (D-62). Linux only.
  void report_placement(std::FILE* out, int threads, const char* when) const;
  Int8Kernel kernel() const { return kernel_; }
  Variant variant() const { return v_; }

 private:
  Epilogue make_epilogue(const QAct& a, const QLinear& l, bool gelu) const;

  const FFNWeights& w_;
  Variant v_;
  QuantConfig qc_;
  Int8Kernel kernel_ = Int8Kernel::Scalar;
  bool fuse_ = true;
  int max_tokens_;
  double prep_ms_ = 0.0;

  QLinear l1_, l2_;            // INT8 weights
  QAct qx_, qh_;               // quantised activations
  Buffer<float> H_;            // [max_tokens, d_ff] FP32 hidden activations
  Buffer<int32_t> acc1_, acc2_;  // int32 accumulators (unfused INT8 only)
};

// ------------------------------------------------------------ metrics -----
inline double rel_l2(const float* a, const float* ref, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - ref[i];
    num += d * d;
    den += static_cast<double>(ref[i]) * ref[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

inline double max_abs_err(const float* a, const float* ref, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - ref[i]));
  return m;
}

}  // namespace ffn
