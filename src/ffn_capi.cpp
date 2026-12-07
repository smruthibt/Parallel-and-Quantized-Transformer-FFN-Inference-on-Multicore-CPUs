// C interface to ffn::FFNRunner (include/ffn_capi.h, D-69). Built only into the shared library
// (make lib), never into the benchmark executables.
#include "ffn_capi.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <sstream>
#include <string>

#include "build_info.h"
#include "ffn.h"

using namespace ffn;

struct ffn_handle {
  struct Path {  // the settings for one range of M
    FFNRunner* runner = nullptr;
    Decomp decomp = Decomp::Auto;
    int tile = 64;
  };
  FFNWeights w;
  std::unique_ptr<FFNRunner> small_runner, large_runner;  // large_runner only for a second FP32 variant
  Path small, large;
  int split = 0;  // M > split uses `large` (split = 0: `large` is a copy of `small`)
  int max_tokens = 0;
  bool released = false;
  std::string desc;
};

namespace {

void set_err(char* err, int err_len, const std::string& msg) {
  if (err && err_len > 0) std::snprintf(err, static_cast<size_t>(err_len), "%s", msg.c_str());
}

void copy_in(Buffer<float>* dst, const float* src, size_t n) {
  dst->resize_uninit(n);
  std::memcpy(dst->data(), src, n * sizeof(float));
}

}  // namespace

extern "C" {

ffn_handle* ffn_create(const float* W1, const float* b1, const float* W2, const float* b2, int d_model, int d_ff,
                       int max_tokens, const char* config, char* err, int err_len) {
  if (!W1 || !b1 || !W2 || !b2 || d_model <= 0 || d_ff <= 0 || max_tokens <= 0) {
    set_err(err, err_len, "null weight pointer or non-positive size");
    return nullptr;
  }
  try {
    Variant v = Variant::OptINT8, v_large = Variant::OptINT8;
    bool have_large_variant = false;
    QuantConfig qc;
    qc.wgran = WeightGran::PerChannel;
    qc.agran = ActGran::PerToken;
    qc.asym = true;  // the accurate recipe (steps 10, 11, 13) unless overridden
    Int8Kernel kernel = Int8Kernel::Auto;
    WeightPlace place = WeightPlace::Main;
    bool release = true;
    auto h = std::make_unique<ffn_handle>();

    std::istringstream in(config ? config : "");
    std::string kv;
    while (in >> kv) {
      const size_t eq = kv.find('=');
      const std::string key = kv.substr(0, eq), val = eq == std::string::npos ? "" : kv.substr(eq + 1);
      bool ok = true;
      if (key == "variant") ok = parse_variant(val, &v) && variant_available(v);
      else if (key == "decomp") ok = parse_decomp(val, &h->small.decomp);
      else if (key == "tile") ok = (h->small.tile = std::atoi(val.c_str())) > 0;
      else if (key == "split") ok = (h->split = std::atoi(val.c_str())) >= 0;
      else if (key == "large_variant") ok = (have_large_variant = true) && parse_variant(val, &v_large) && variant_available(v_large);
      else if (key == "large_decomp") ok = parse_decomp(val, &h->large.decomp);
      else if (key == "large_tile") ok = (h->large.tile = std::atoi(val.c_str())) > 0;
      else if (key == "kernel") ok = parse_kernel(val, &kernel);
      else if (key == "wq") ok = parse_wgran(val, &qc.wgran);
      else if (key == "agran") ok = parse_agran(val, &qc.agran);
      else if (key == "aq") ok = (val == "asym" || val == "sym") && ((qc.asym = val == "asym"), true);
      else if (key == "place") ok = parse_place(val, &place);
      else if (key == "release_fp32") ok = (val == "0" || val == "1") && ((release = val == "1"), true);
      else ok = false;
      if (!ok) {
        set_err(err, err_len, "bad config entry '" + kv + "'");
        return nullptr;
      }
    }
    if (h->split == 0) {
      h->large = h->small;
      v_large = v;
    } else if (!have_large_variant) {
      v_large = v;
    }
    if (v_large != v && (variant_is_int8(v) || variant_is_int8(v_large))) {
      set_err(err, err_len, "large_variant may differ from variant only between FP32 variants");
      return nullptr;
    }

    h->w.d_model = d_model;
    h->w.d_ff = d_ff;
    h->max_tokens = max_tokens;
    copy_in(&h->w.W1, W1, static_cast<size_t>(d_model) * d_ff);
    copy_in(&h->w.b1, b1, static_cast<size_t>(d_ff));
    copy_in(&h->w.W2, W2, static_cast<size_t>(d_ff) * d_model);
    copy_in(&h->w.b2, b2, static_cast<size_t>(d_model));

    const WeightPlace saved_place = g_weight_place;
    g_weight_place = place;  // read by pack_b inside the runner's constructor
    // A separate small-M FP32 runner only ever sees M <= split rows: size its workspace for that.
    const int small_max = (v_large != v) ? std::min(h->split, max_tokens) : max_tokens;
    h->small_runner = std::make_unique<FFNRunner>(h->w, v, qc, kernel, small_max);
    if (v_large != v) h->large_runner = std::make_unique<FFNRunner>(h->w, v_large, qc, kernel, max_tokens);
    g_weight_place = saved_place;
    h->small.runner = h->small_runner.get();
    h->large.runner = h->large_runner ? h->large_runner.get() : h->small_runner.get();

    if (variant_is_int8(v) && release) {  // the INT8 run paths read only the quantised copies (and d_model, d_ff)
      h->w.W1 = Buffer<float>();
      h->w.b1 = Buffer<float>();
      h->w.W2 = Buffer<float>();
      h->w.b2 = Buffer<float>();
      h->released = true;
    }

    std::ostringstream d;
    auto path = [&d](const char* label, const ffn_handle::Path& p) {
      d << label << variant_name(p.runner->variant()) << " decomp=" << decomp_name(p.decomp);
      if (p.runner->variant() == Variant::MidtermFP32) d << " tile=" << p.tile;
    };
    path("", h->small);
    if (h->split > 0) {
      d << " | M>" << h->split << ": ";
      path("", h->large);
    }
    if (variant_is_int8(v)) {
      d << " kernel=" << kernel_name(h->small.runner->kernel()) << " " << qc.describe() << " place=" << place_name(place)
        << " release_fp32=" << (h->released ? 1 : 0);
    }
    d << " d_model=" << d_model << " d_ff=" << d_ff << " max_tokens=" << max_tokens;
    h->desc = d.str();
    return h.release();
  } catch (const std::exception& e) {
    set_err(err, err_len, std::string("exception: ") + e.what());
  } catch (...) {
    set_err(err, err_len, "unknown exception");
  }
  return nullptr;
}

int ffn_run(ffn_handle* h, const float* X, int M, float* Y) {
  if (!h || !X || !Y || M <= 0 || M > h->max_tokens) return -1;
  try {
    const ffn_handle::Path& p = (h->split > 0 && M > h->split) ? h->large : h->small;
    g_decomp = p.decomp;
    g_midterm_tile = p.tile;
    p.runner->run(X, M, Y);
    return 0;
  } catch (...) {
    return -1;
  }
}

void ffn_destroy(ffn_handle* h) { delete h; }

double ffn_prep_ms(const ffn_handle* h) { return h ? h->small.runner->prep_ms() : 0.0; }

size_t ffn_resident_bytes(const ffn_handle* h) {
  if (!h) return 0;
  const MemoryReport r = h->small.runner->memory(0);  // FP32 runners share one copy: count it once
  size_t bytes = r.weight_bytes + r.meta_bytes;
  if (variant_is_int8(h->small.runner->variant()))  // FP32 copy still held unless released
    bytes += h->w.W1.bytes() + h->w.b1.bytes() + h->w.W2.bytes() + h->w.b2.bytes();
  return bytes;
}

size_t ffn_workspace_bytes(const ffn_handle* h) {
  if (!h) return 0;
  const int small_max = h->large_runner ? std::min(h->split, h->max_tokens) : h->max_tokens;
  size_t bytes = h->small.runner->memory(small_max).workspace_bytes;
  if (h->large_runner) bytes += h->large_runner->memory(h->max_tokens).workspace_bytes;
  return bytes;
}

const char* ffn_describe(const ffn_handle* h) { return h ? h->desc.c_str() : ""; }

void ffn_set_threads(int threads) {
  if (threads <= 0) return;
  set_threads(threads);
  set_blas_threads(threads);
}

int ffn_get_threads(void) { return max_threads(); }

const char* ffn_build_info(void) { return FFN_CXX " " FFN_CXXFLAGS; }

}  // extern "C"
