/* Midterm 1b: loop reordering + cache blocking. Single thread.
 *
 * ONE OF THE FOUR FILES YOU SUBMIT. Read include/gemm.h for the contract.
 *
 * Two changes to gemm_naive.c, and your report should show what each buys:
 *   1. ikj order, so the inner loop walks a row of B and a row of C with
 *      stride 1 instead of a column of B with stride n.
 *   2. Blocking: work on tile x tile sub-blocks of C (and a tile-deep slice of
 *      k) so the pieces of A, B and C in flight stay in cache while they are
 *      reused. opts->tile is the knob; sweep it.
 * n is a multiple of 32, not of tile -- handle the partial last tile.
 *
 * Built WITHOUT -fopenmp and WITHOUT -march=native: this stage is what one
 * core does with the memory hierarchy, nothing else. A `#pragma omp` here is
 * ignored; an #include <omp.h> or an intrinsic fails to compile.
 *
 * Build and test:
 *   make gemm_tiled
 *   ./gemm_tiled --n=1024 --tile=64
 * The harness prints PASS or FAIL against its reference. A kernel that adds
 * each C[i][j]'s k terms in increasing k, straight into C, reports exactly
 * 0.0; a register accumulator added to C at the end reports ~1e-7. Both pass.
 */

#include "gemm.h"

void gemm(int n, const float * restrict A, const float * restrict B,
          float * restrict C,
          const gemm_opts * opts)
{
    if (n <= 0) return;
    int tile = opts->tile > 0 ? opts->tile : 64;
    if (tile > n) tile = n;
    const int blocks = 1 + (n - 1) / tile;

    /* --tile is the block edge in all three dimensions. A C tile remains
     * the output working set as k blocks are visited in increasing order.
     * With tile >= n this reduces to the unblocked ikj loop, which is useful
     * for measuring loop reordering separately from cache blocking. */
    for (int bi = 0; bi < blocks; ++bi) {
        const int ii = bi * tile;
        const int ie = ii + (tile < n - ii ? tile : n - ii);
        for (int bj = 0; bj < blocks; ++bj) {
            const int jj = bj * tile;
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
