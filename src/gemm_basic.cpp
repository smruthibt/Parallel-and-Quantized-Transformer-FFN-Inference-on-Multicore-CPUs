// FP32 and basic INT8 GEMM. Both precisions share one i-k-j loop template, so
// serial-FP32 vs serial-INT8 isolates the effect of the data type alone.
#include "gemm.h"

namespace ffn {

Decomp g_decomp = Decomp::Auto;

const char* decomp_name(Decomp d) {
  switch (d) {
    case Decomp::Auto: return "auto";
    case Decomp::Rows: return "rows";
    case Decomp::Tiles: return "tiles";
  }
  return "?";
}

bool parse_decomp(const std::string& s, Decomp* d) {
  for (Decomp c : {Decomp::Auto, Decomp::Rows, Decomp::Tiles}) {
    if (s == decomp_name(c)) {
      *d = c;
      return true;
    }
  }
  return false;
}

Tiling choose_tiling(int M, int N, int threads, int col_align, int row_align) {
  Tiling t;
  threads = std::max(1, threads);
  if (g_decomp == Decomp::Rows) {
    t.tm = round_up_int(ceil_div(M, threads), row_align);
    t.tn = round_up_int(N, col_align);
    return t;
  }
  if (g_decomp == Decomp::Auto) {
    // Row blocks first (full-width rows keep long unit-stride streams), at most
    // one per thread; then just enough column blocks that every thread gets
    // the same number of tiles.
    const int row_groups = ceil_div(M, row_align);
    const int mb_want = std::min(row_groups, threads);
    t.tm = round_up_int(ceil_div(M, mb_want), row_align);
    const int mb = ceil_div(M, t.tm);
    const int max_nb = std::max(1, ceil_div(N, col_align));
    int nb = std::min(max_nb, ceil_div(threads, mb));
    while ((mb * nb) % threads != 0 && nb < max_nb) ++nb;
    t.tn = round_up_int(ceil_div(N, nb), col_align);
    return t;
  }
  t.tm = std::min(M, 16);  // 16 is a multiple of every kernel's MR (1, 2, 4)
  const int mb = ceil_div(M, t.tm);
  // Aim for >= 4 tiles per thread so static scheduling stays balanced, but do
  // not make column tiles narrower than col_align (>= one 128 B line of floats).
  const int want_nb = std::max(1, ceil_div(4 * threads, mb));
  int tn = round_up_int(ceil_div(N, want_nb), col_align);
  tn = std::max(col_align, std::min(tn, 512));
  t.tn = std::min(tn, round_up_int(N, col_align));
  return t;
}

// C[i0:i1, j0:j1] = A[i0:i1, :] * B[:, j0:j1]. The j loop is unit-stride in B
// and C, so the compiler vectorises it without needing -ffast-math (no
// floating-point reduction is reassociated).
template <class TA, class TB, class TC>
static inline void ikj_block(const TA* __restrict A, int lda, const TB* __restrict B, int ldb,
                             TC* __restrict C, int ldc, int i0, int i1, int j0, int j1, int K) {
  for (int i = i0; i < i1; ++i) {
    TC* __restrict c = C + static_cast<size_t>(i) * ldc;
    for (int j = j0; j < j1; ++j) c[j] = TC(0);
    const TA* __restrict a = A + static_cast<size_t>(i) * lda;
    for (int k = 0; k < K; ++k) {
      const TC aik = static_cast<TC>(a[k]);
      const TB* __restrict b = B + static_cast<size_t>(k) * ldb;
      for (int j = j0; j < j1; ++j) c[j] += aik * static_cast<TC>(b[j]);
    }
  }
}

template <class TA, class TB, class TC>
static void ikj_parallel(const TA* A, int lda, const TB* B, TC* C, int M, int K, int N) {
  const Tiling t = choose_tiling(M, N, max_threads(), 32);
  const int mb = ceil_div(M, t.tm), nb = ceil_div(N, t.tn);
#pragma omp parallel for collapse(2) schedule(runtime)
  for (int bi = 0; bi < mb; ++bi) {
    for (int bj = 0; bj < nb; ++bj) {
      const int i0 = bi * t.tm, i1 = std::min(M, i0 + t.tm);
      const int j0 = bj * t.tn, j1 = std::min(N, j0 + t.tn);
      ikj_block(A, lda, B, N, C, N, i0, i1, j0, j1, K);
    }
  }
}

void gemm_f32_serial(const float* A, int lda, const float* B, float* C, int M, int K, int N) {
  ikj_block(A, lda, B, N, C, N, 0, M, 0, N, K);
}

void gemm_f32_parallel(const float* A, int lda, const float* B, float* C, int M, int K, int N) {
  ikj_parallel(A, lda, B, C, M, K, N);
}

void gemm_s8_serial(const int8_t* A, int lda, const int8_t* B, int32_t* C, int M, int K, int N) {
  ikj_block(A, lda, B, N, C, N, 0, M, 0, N, K);
}

void gemm_s8_parallel(const int8_t* A, int lda, const int8_t* B, int32_t* C, int M, int K, int N) {
  ikj_parallel(A, lda, B, C, M, K, N);
}

}  // namespace ffn
