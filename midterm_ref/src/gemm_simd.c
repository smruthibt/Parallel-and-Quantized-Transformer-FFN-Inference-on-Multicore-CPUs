/* Midterm 1d: the threaded kernel with a vectorised micro-kernel.
 *
 * ONE OF THE FOUR FILES YOU SUBMIT. Read include/gemm.h for the contract.
 *
 * Start from your gemm_omp.c. This is the only file built with -march=native,
 * so it is the only one where AVX2/FMA exists -- whether you write the
 * intrinsics yourself or let the compiler vectorise (-O3 -march=native,
 * `restrict`, and -fopt-info-vec to see what it did). Either way the report
 * has to show what changed and how close to peak it got.
 *
 * What the SIMD stage is really about is not the 8-wide multiply, it is
 * keeping a small block of C in registers across the whole k loop so that the
 * inner loop does FMAs, not loads and stores of C. A micro-kernel of a few
 * rows by one or two vector widths of columns, fed by a broadcast of A and a
 * vector load of B, is the standard shape; packing the slice of B (or A) it
 * reads into a contiguous buffer first removes the stride-n accesses.
 *
 * n is a multiple of 32, so the column loop has no vector tail; the row loop
 * may have one if your micro-kernel is, say, 6 rows tall.
 *
 * Expect a small nonzero relative error here (~1e-7): _mm256_fmadd_ps rounds
 * a*b+c once where the reference rounds twice. It passes; an error near the
 * tolerance (1e-4) is a bug.
 *
 * Build and test:
 *   make gemm_simd
 *   ./gemm_simd --n=4096 --threads=16
 */

#include <omp.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include "gemm.h"

#if defined(__AVX2__) && defined(__FMA__)
/* Four rows x sixteen columns: eight independent vector accumulators.
 * Keep C in registers over a full k tile, reusing each B vector for all
 * four rows. Unaligned loads also support odd --tile values and panel
 * origins that are not a vector boundary. There is no operand packing or
 * allocation; all work is inside the measured call. */
static inline void kernel_4x16(int n, int kb, int ke,
                              const float * restrict a,
                              const float * restrict b,
                              float * restrict c)
{
    __m256 c00 = _mm256_loadu_ps(c);
    __m256 c01 = _mm256_loadu_ps(c + 8);
    __m256 c10 = _mm256_loadu_ps(c + (size_t)n);
    __m256 c11 = _mm256_loadu_ps(c + (size_t)n + 8);
    __m256 c20 = _mm256_loadu_ps(c + (size_t)2 * n);
    __m256 c21 = _mm256_loadu_ps(c + (size_t)2 * n + 8);
    __m256 c30 = _mm256_loadu_ps(c + (size_t)3 * n);
    __m256 c31 = _mm256_loadu_ps(c + (size_t)3 * n + 8);
    for (int k = kb; k < ke; ++k) {
        const __m256 b0 = _mm256_loadu_ps(b + (size_t)k * n);
        const __m256 b1 = _mm256_loadu_ps(b + (size_t)k * n + 8);
        __m256 av = _mm256_set1_ps(a[k]);
        c00 = _mm256_fmadd_ps(av, b0, c00);
        c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_set1_ps(a[(size_t)n + k]);
        c10 = _mm256_fmadd_ps(av, b0, c10);
        c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_set1_ps(a[(size_t)2 * n + k]);
        c20 = _mm256_fmadd_ps(av, b0, c20);
        c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_set1_ps(a[(size_t)3 * n + k]);
        c30 = _mm256_fmadd_ps(av, b0, c30);
        c31 = _mm256_fmadd_ps(av, b1, c31);
    }
    _mm256_storeu_ps(c, c00);
    _mm256_storeu_ps(c + 8, c01);
    _mm256_storeu_ps(c + (size_t)n, c10);
    _mm256_storeu_ps(c + (size_t)n + 8, c11);
    _mm256_storeu_ps(c + (size_t)2 * n, c20);
    _mm256_storeu_ps(c + (size_t)2 * n + 8, c21);
    _mm256_storeu_ps(c + (size_t)3 * n, c30);
    _mm256_storeu_ps(c + (size_t)3 * n + 8, c31);
}
#endif

/* Edge rectangles also handle arbitrary tile sizes: although n is a
 * multiple of 32, a tile's column width need not be a multiple of eight. */
static inline void edge(int n, int ib, int ie, int jb, int je, int kb, int ke,
                        const float * restrict A, const float * restrict B,
                        float * restrict C)
{
    for (int i = ib; i < ie; ++i) {
        int j = jb;
#if defined(__AVX2__) && defined(__FMA__)
        for (; j + 8 <= je; j += 8) {
            __m256 acc = _mm256_loadu_ps(C + (size_t)i * n + j);
            for (int k = kb; k < ke; ++k)
                acc = _mm256_fmadd_ps(_mm256_set1_ps(A[(size_t)i * n + k]),
                                    _mm256_loadu_ps(B + (size_t)k * n + j), acc);
            _mm256_storeu_ps(C + (size_t)i * n + j, acc);
        }
#endif
        for (int k = kb; k < ke; ++k) {
            const float aik = A[(size_t)i * n + k];
            for (int col = j; col < je; ++col)
                C[(size_t)i * n + col] += aik * B[(size_t)k * n + col];
        }
    }
}

void gemm(int n, const float * restrict A, const float * restrict B,
          float * restrict C,
          const gemm_opts * opts)
{
    if (n <= 0) return;
    int tile = opts->tile > 0 ? opts->tile : 64;
    if (tile > n) tile = n;
    const int blocks = 1 + (n - 1) / tile;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int bi = 0; bi < blocks; ++bi) {
        for (int bj = 0; bj < blocks; ++bj) {
            const int ii = bi * tile, jj = bj * tile;
            const int ie = ii + (tile < n - ii ? tile : n - ii);
            const int je = jj + (tile < n - jj ? tile : n - jj);
            for (int bk = 0; bk < blocks; ++bk) {
                const int kk = bk * tile;
                const int ke = kk + (tile < n - kk ? tile : n - kk);
                int i = ii;
#if defined(__AVX2__) && defined(__FMA__)
                for (; i + 4 <= ie; i += 4) {
                    int j = jj;
                    for (; j + 16 <= je; j += 16)
                        kernel_4x16(n, kk, ke, A + (size_t)i * n,
                                    B + j, C + (size_t)i * n + j);
                    edge(n, i, i + 4, j, je, kk, ke, A, B, C);
                }
#endif
                edge(n, i, ie, jj, je, kk, ke, A, B, C);
            }
        }
    }
}
