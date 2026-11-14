/* Midterm 1c: the tiled kernel, threaded with OpenMP.
 *
 * ONE OF THE FOUR FILES YOU SUBMIT. Read include/gemm.h for the contract.
 *
 * Start from your gemm_tiled.c (copy it in; the files are built separately
 * and must each be complete). Then decide what the threads share: tiles of C
 * are independent, so a parallel loop over them needs no reduction and no
 * atomics -- and if no two threads ever write the same C[i][j], the result
 * stays bit-identical to the serial kernel. Splitting k across threads instead
 * would need one or the other; say in your report why you did not.
 *
 * The harness applies --threads before calling you (do not call
 * omp_set_num_threads yourself); opts->nthreads tells you how many.
 *
 * 1c asks for S(t), E(t) and Amdahl's f from the data: run --threads=1,2,4,...
 * at a fixed N. The serial fraction is what is left when the parallel loop is
 * perfectly split -- if f comes out large, look for work outside it.
 *
 * Built with -fopenmp, WITHOUT -march=native: an intrinsic here fails to
 * compile. That is on purpose.
 *
 * Build and test:
 *   make gemm_omp
 *   ./gemm_omp --n=2048 --threads=8
 */

#include <omp.h>
#include "gemm.h"

void gemm(int n, const float * restrict A, const float * restrict B,
          float * restrict C,
          const gemm_opts * opts)
{
    if (n <= 0) return;
    int tile = opts->tile > 0 ? opts->tile : 64;
    if (tile > n) tile = n;
    const int blocks = 1 + (n - 1) / tile;

    /* Each iteration owns a disjoint C tile for ALL k blocks. Collapsing
     * only the output dimensions supplies parallel work without a reduction
     * or any shared C writes. The harness selects the thread count. */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int bi = 0; bi < blocks; ++bi) {
        for (int bj = 0; bj < blocks; ++bj) {
            const int ii = bi * tile, jj = bj * tile;
            const int ie = ii + (tile < n - ii ? tile : n - ii);
            const int je = jj + (tile < n - jj ? tile : n - jj);
            for (int bk = 0; bk < blocks; ++bk) {
                const int kk = bk * tile;
                const int ke = kk + (tile < n - kk ? tile : n - kk);
                for (int i = ii; i < ie; ++i) {
                    float * restrict c = C + (size_t)i * n;
                    const float * restrict a = A + (size_t)i * n;
                    for (int k = kk; k < ke; ++k) {
                        const float aik = a[k];
                        const float * restrict b = B + (size_t)k * n;
                        for (int j = jj; j < je; ++j)
                            c[j] += aik * b[j];
                    }
                }
            }
        }
    }
}
