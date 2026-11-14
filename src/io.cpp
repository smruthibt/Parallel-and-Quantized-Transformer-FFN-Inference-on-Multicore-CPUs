#include <cstdio>

#include "ffn.h"

namespace ffn {

namespace {

struct File {
  std::FILE* f = nullptr;
  ~File() {
    if (f) std::fclose(f);
  }
};

bool read_exact(std::FILE* f, void* dst, size_t bytes) { return std::fread(dst, 1, bytes, f) == bytes; }

bool read_header(std::FILE* f, const char* magic, int* a, int* b, std::string* err) {
  char m[8];
  int32_t dims[2];
  if (!read_exact(f, m, 8) || std::memcmp(m, magic, 8) != 0) {
    *err = std::string("bad magic, expected ") + std::string(magic, 8);
    return false;
  }
  if (!read_exact(f, dims, sizeof(dims)) || dims[0] <= 0 || dims[1] <= 0) {
    *err = "bad header dimensions";
    return false;
  }
  *a = dims[0];
  *b = dims[1];
  return true;
}

bool read_floats(std::FILE* f, Buffer<float>* buf, size_t n, std::string* err) {
  buf->resize(n);
  if (!read_exact(f, buf->data(), n * sizeof(float))) {
    *err = "file truncated";
    return false;
  }
  return true;
}

void fill_normal(Rng& rng, float* p, size_t n, double stddev) {
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<float>(rng.normal() * stddev);
}

}  // namespace

bool load_ffn_weights(const std::string& path, FFNWeights* w, std::string* err) {
  File file;
  file.f = std::fopen(path.c_str(), "rb");
  if (!file.f) {
    *err = "cannot open " + path;
    return false;
  }
  int d = 0, f = 0;
  if (!read_header(file.f, "FFNW0001", &d, &f, err)) return false;
  w->d_model = d;
  w->d_ff = f;
  const size_t df = static_cast<size_t>(d) * f;
  return read_floats(file.f, &w->W1, df, err) && read_floats(file.f, &w->b1, f, err) &&
         read_floats(file.f, &w->W2, df, err) && read_floats(file.f, &w->b2, d, err);
}

bool load_ffn_acts(const std::string& path, Buffer<float>* X, Buffer<float>* Yref, int* n_tokens, int* d_model,
                   std::string* err) {
  File file;
  file.f = std::fopen(path.c_str(), "rb");
  if (!file.f) {
    *err = "cannot open " + path;
    return false;
  }
  if (!read_header(file.f, "FFNA0001", n_tokens, d_model, err)) return false;
  const size_t n = static_cast<size_t>(*n_tokens) * *d_model;
  return read_floats(file.f, X, n, err) && read_floats(file.f, Yref, n, err);
}

void synthetic_weights(int d_model, int d_ff, uint64_t seed, FFNWeights* w) {
  Rng rng(seed);
  w->d_model = d_model;
  w->d_ff = d_ff;
  const size_t df = static_cast<size_t>(d_model) * d_ff;
  w->W1.resize(df);
  w->b1.resize(d_ff);
  w->W2.resize(df);
  w->b2.resize(d_model);
  fill_normal(rng, w->W1.data(), df, 0.02);
  fill_normal(rng, w->b1.data(), d_ff, 0.02);
  fill_normal(rng, w->W2.data(), df, 0.02);
  fill_normal(rng, w->b2.data(), d_model, 0.02);
}

void synthetic_acts(int n_tokens, int d_model, uint64_t seed, Buffer<float>* X) {
  Rng rng(seed);
  const size_t n = static_cast<size_t>(n_tokens) * d_model;
  X->resize(n);
  fill_normal(rng, X->data(), n, 1.0);
}

}  // namespace ffn
