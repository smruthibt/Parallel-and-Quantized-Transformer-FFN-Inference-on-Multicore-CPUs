// Quantisation of weights (one-time) and activations (every inference).
#pragma once

#include <string>

#include "common.h"
#include "gemm.h"

namespace ffn {

enum class WeightGran { PerTensor, PerChannel };  // per-channel = per output column
enum class ActGran { PerTensor, PerToken };        // per-token = per row of the activation

struct QuantConfig {
  WeightGran wgran = WeightGran::PerChannel;
  ActGran agran = ActGran::PerTensor;
  bool asym = false;  // asymmetric (zero-point) activation quantisation

  std::string describe() const;  // e.g. "w:per_channel a:sym/per_tensor"
};

// A quantised linear layer y = x W (+ b), W [K, N] in the GPT-2 Conv1D layout.
// Weights are always symmetric int8 in [-127, 127].
struct QLinear {
  int K = 0, N = 0;
  WeightGran gran = WeightGran::PerChannel;
  Buffer<int8_t> q_kn;     // [K, N]  for the basic kernels (empty if only packed)
  PackedB packed;          // repacked copy for the optimised kernels (empty if unused)
  Buffer<float> scale;     // [N]; per-tensor stores one value N times (counted as 4 B)
  Buffer<int32_t> colsum;  // [N]  sum_k q[k, j], only needed for asymmetric activations
  Buffer<float> bias;      // [N]  kept in FP32

  size_t weight_bytes() const { return q_kn.bytes() + packed.bytes(); }
  size_t scale_bytes() const { return gran == WeightGran::PerTensor ? sizeof(float) : scale.bytes(); }
};

// Quantise W [K, N]; builds q_kn when want_basic, and the packed layout for
// `kernel` when want_packed.
void quantize_linear(const float* W, const float* bias, int K, int N, WeightGran gran, bool asym_act,
                     bool want_basic, bool want_packed, Int8Kernel kernel, QLinear* out);

// Quantised activation matrix [M, ld], ld >= K. Columns K..ld are zero.
struct QAct {
  int M = 0, K = 0, ld = 0;
  Buffer<int8_t> q;
  Buffer<float> scale;  // [M] (per-tensor: same value repeated)
  Buffer<int32_t> zero; // [M] zero points (0 when symmetric)
  void allocate(int max_rows, int K_, int ld_);
};

// Dynamic quantisation: computes ranges from X itself, then quantises.
//   symmetric : s = max|x| / 127,              q = clamp(round(x/s), -127, 127)
//   asymmetric: s = (max(x,0) - min(x,0))/255, q = clamp(round(x/s) + z, -128, 127)
void quantize_act(const float* X, int M, int K, int ldx, const QuantConfig& cfg, QAct* out, bool parallel);

// Element-wise passes (also used by the FP32 pipelines).
void bias_gelu_inplace(float* H, const float* bias, int M, int N, bool parallel);
void bias_add_inplace(float* Y, const float* bias, int M, int N, bool parallel);
void dequant_epilogue(const int32_t* acc, int M, int N, const Epilogue& e, float* out, bool parallel);

bool parse_wgran(const std::string& s, WeightGran* g);
bool parse_agran(const std::string& s, ActGran* g);

}  // namespace ffn
