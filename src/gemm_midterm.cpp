// FP32 baseline adapted from the midterm's gemm_simd.c (verbatim copy in
// midterm_ref/src/gemm_simd.c). Unchanged from the midterm: tile x tile x tile
// blocking, OpenMP over 2-D tiles of C with collapse(2) schedule(static), k
// blocks visited in order inside each C tile, the 4x16 register micro-kernel
// (broadcast A, vector-load B, FMA into 8 AVX2 accumulators), and the edge code.
//
// Changes (decisions.md D-23, D-31, D-32):
//  1. Rectangular C[M,N] = A[M,K] * B[K,N] with separate leading dimensions
//     (the midterm was square n x n, n a multiple of 32).
//  2. zero_c: each thread zeroes the C tile it owns before its k loop, so the
//     FFN gets C = A*B (the midterm contract was C += A*B).
//  3. A NEON port of the micro-kernel and edge loop for Apple Silicon (the
//     midterm kernel is AVX2+FMA only; without either it ran the scalar edge).
#include "gemm.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MIDTERM_AVX2 1
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define MIDTERM_NEON 1
#endif

namespace ffn {

int g_midterm_tile = 64;  // midterm default (--tile); its tuned values were 256 on Rome, 48 on Turin

const char* midterm_kernel_flavor() {
#if defined(MIDTERM_AVX2)
  return "avx2-fma 4x16 (midterm, unchanged)";
#elif defined(MIDTERM_NEON)
  return "neon 4x16 (port of the midterm AVX2 kernel)";
#else
  return "scalar edge only";
#endif
}

namespace {

#if defined(MIDTERM_AVX2)
// Four rows x sixteen columns: eight vector accumulators kept in registers
// over a full k tile, each B vector reused for all four rows.
inline void kernel_4x16(int lda, int ldb, int ldc, int kb, int ke, const float* __restrict a,
                        const float* __restrict b, float* __restrict c) {
  __m256 c00 = _mm256_loadu_ps(c);
  __m256 c01 = _mm256_loadu_ps(c + 8);
  __m256 c10 = _mm256_loadu_ps(c + static_cast<size_t>(ldc));
  __m256 c11 = _mm256_loadu_ps(c + static_cast<size_t>(ldc) + 8);
  __m256 c20 = _mm256_loadu_ps(c + static_cast<size_t>(2) * ldc);
  __m256 c21 = _mm256_loadu_ps(c + static_cast<size_t>(2) * ldc + 8);
  __m256 c30 = _mm256_loadu_ps(c + static_cast<size_t>(3) * ldc);
  __m256 c31 = _mm256_loadu_ps(c + static_cast<size_t>(3) * ldc + 8);
  for (int k = kb; k < ke; ++k) {
    const __m256 b0 = _mm256_loadu_ps(b + static_cast<size_t>(k) * ldb);
    const __m256 b1 = _mm256_loadu_ps(b + static_cast<size_t>(k) * ldb + 8);
    __m256 av = _mm256_set1_ps(a[k]);
    c00 = _mm256_fmadd_ps(av, b0, c00);
    c01 = _mm256_fmadd_ps(av, b1, c01);
    av = _mm256_set1_ps(a[static_cast<size_t>(lda) + k]);
    c10 = _mm256_fmadd_ps(av, b0, c10);
    c11 = _mm256_fmadd_ps(av, b1, c11);
    av = _mm256_set1_ps(a[static_cast<size_t>(2) * lda + k]);
    c20 = _mm256_fmadd_ps(av, b0, c20);
    c21 = _mm256_fmadd_ps(av, b1, c21);
    av = _mm256_set1_ps(a[static_cast<size_t>(3) * lda + k]);
    c30 = _mm256_fmadd_ps(av, b0, c30);
    c31 = _mm256_fmadd_ps(av, b1, c31);
  }
  _mm256_storeu_ps(c, c00);
  _mm256_storeu_ps(c + 8, c01);
  _mm256_storeu_ps(c + static_cast<size_t>(ldc), c10);
  _mm256_storeu_ps(c + static_cast<size_t>(ldc) + 8, c11);
  _mm256_storeu_ps(c + static_cast<size_t>(2) * ldc, c20);
  _mm256_storeu_ps(c + static_cast<size_t>(2) * ldc + 8, c21);
  _mm256_storeu_ps(c + static_cast<size_t>(3) * ldc, c30);
  _mm256_storeu_ps(c + static_cast<size_t>(3) * ldc + 8, c31);
}
#elif defined(MIDTERM_NEON)
// Same 4x16 shape with 128-bit NEON: 16 accumulators (4 per row) out of 32
// vector registers; vfmaq_f32(acc, b, a) = acc + b * a, fused like vfmadd.
inline void kernel_4x16(int lda, int ldb, int ldc, int kb, int ke, const float* __restrict a,
                        const float* __restrict b, float* __restrict c) {
  float32x4_t acc[4][4];
  for (int r = 0; r < 4; ++r)
    for (int q = 0; q < 4; ++q) acc[r][q] = vld1q_f32(c + static_cast<size_t>(r) * ldc + 4 * q);
  for (int k = kb; k < ke; ++k) {
    const float* bk = b + static_cast<size_t>(k) * ldb;
    const float32x4_t bv[4] = {vld1q_f32(bk), vld1q_f32(bk + 4), vld1q_f32(bk + 8), vld1q_f32(bk + 12)};
    for (int r = 0; r < 4; ++r) {
      const float32x4_t av = vdupq_n_f32(a[static_cast<size_t>(r) * lda + k]);
      for (int q = 0; q < 4; ++q) acc[r][q] = vfmaq_f32(acc[r][q], bv[q], av);
    }
  }
  for (int r = 0; r < 4; ++r)
    for (int q = 0; q < 4; ++q) vst1q_f32(c + static_cast<size_t>(r) * ldc + 4 * q, acc[r][q]);
}
#endif

// Edge rectangles: one vector width of columns at a time, then scalar.
inline void edge(int lda, int ldb, int ldc, int ib, int ie, int jb, int je, int kb, int ke, const float* __restrict A,
                 const float* __restrict B, float* __restrict C) {
  for (int i = ib; i < ie; ++i) {
    int j = jb;
#if defined(MIDTERM_AVX2)
    for (; j + 8 <= je; j += 8) {
      __m256 acc = _mm256_loadu_ps(C + static_cast<size_t>(i) * ldc + j);
      for (int k = kb; k < ke; ++k)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(A[static_cast<size_t>(i) * lda + k]),
                              _mm256_loadu_ps(B + static_cast<size_t>(k) * ldb + j), acc);
      _mm256_storeu_ps(C + static_cast<size_t>(i) * ldc + j, acc);
    }
#elif defined(MIDTERM_NEON)
    for (; j + 4 <= je; j += 4) {
      float32x4_t acc = vld1q_f32(C + static_cast<size_t>(i) * ldc + j);
      for (int k = kb; k < ke; ++k)
        acc = vfmaq_f32(acc, vld1q_f32(B + static_cast<size_t>(k) * ldb + j),
                        vdupq_n_f32(A[static_cast<size_t>(i) * lda + k]));
      vst1q_f32(C + static_cast<size_t>(i) * ldc + j, acc);
    }
#endif
    for (int k = kb; k < ke; ++k) {
      const float aik = A[static_cast<size_t>(i) * lda + k];
      for (int col = j; col < je; ++col)
        C[static_cast<size_t>(i) * ldc + col] += aik * B[static_cast<size_t>(k) * ldb + col];
    }
  }
}

}  // namespace

void gemm_midterm(const float* A, int lda, const float* B, int ldb, float* C, int ldc, int M, int K, int N, int tile,
                  bool zero_c) {
  if (M <= 0 || N <= 0) return;
  if (tile <= 0) tile = 64;
  const int mblocks = ceil_div(M, tile), nblocks = ceil_div(N, tile), kblocks = ceil_div(K, tile);

#pragma omp parallel for collapse(2) schedule(static)
  for (int bi = 0; bi < mblocks; ++bi) {
    for (int bj = 0; bj < nblocks; ++bj) {
      const int ii = bi * tile, jj = bj * tile;
      const int ie = std::min(M, ii + tile), je = std::min(N, jj + tile);
      if (zero_c)
        for (int i = ii; i < ie; ++i)
          std::memset(C + static_cast<size_t>(i) * ldc + jj, 0, sizeof(float) * (je - jj));
      for (int bk = 0; bk < kblocks; ++bk) {
        const int kk = bk * tile;
        const int ke = std::min(K, kk + tile);
        int i = ii;
#if defined(MIDTERM_AVX2) || defined(MIDTERM_NEON)
        for (; i + 4 <= ie; i += 4) {
          int j = jj;
          for (; j + 16 <= je; j += 16)
            kernel_4x16(lda, ldb, ldc, kk, ke, A + static_cast<size_t>(i) * lda, B + j,
                        C + static_cast<size_t>(i) * ldc + j);
          edge(lda, ldb, ldc, i, i + 4, j, je, kk, ke, A, B, C);
        }
#endif
        edge(lda, ldb, ldc, i, ie, jj, je, kk, ke, A, B, C);
      }
    }
  }
}

}  // namespace ffn
