/* Midterm 2a: Stationary-C SUMMA on a p x p grid.
 *
 * ONE OF THE FOUR FILES YOU SUBMIT. Read include/gemm_mpi.h for the contract
 * and midterm.md for the algorithm. The local multiply is YOUR gemm() from
 * Part 1: the Makefile links this file with one of your Part 1 kernels
 * (LOCAL_GEMM=simd by default), so call gemm(), do not rewrite it.
 *
 * The algorithm, per call:
 *   for k in 0 .. p-1:
 *     the rank at (row, k) broadcasts its A block along process-row `row`
 *     the rank at (k, col) broadcasts its B block along process-column `col`
 *     C_ij += A_ik * B_kj                           <- gemm(b, ...)
 * Every rank takes part in every step, as sender or receiver. The two
 * communicators that make "along my row" and "along my column" one MPI call
 * each are built once, in setup.
 *
 * Rules:
 *   - no main(), no MPI_Init/MPI_Finalize, no omp_set_num_threads()
 *   - use the `comm` you are given, not MPI_COMM_WORLD
 *   - allocate and split communicators in setup only; gemm_mpi() is timed
 *
 * Build and test (--bind-to none, or every rank's threads share a core):
 *   make gemm_mpi
 *   mpirun -n 4 --bind-to none ./gemm_mpi --n=384 --threads=2
 *   mpirun -n 9 --bind-to none ./gemm_mpi --n=1536 --threads=2
 * The harness prints PASS or FAIL against its reference.
 */

#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>
#include "gemm_mpi.h"

typedef struct summa_ctx
{
    summa_grid grid;
    gemm_opts  opts;      //gemm_mpi() does not receive opts; keep a copy

    MPI_Comm   row_comm;  //the p ranks in my grid row
    MPI_Comm   col_comm;  //the p ranks in my grid column

    float    * A_buf;     //the A_ik panel for the current step
    float    * B_buf;     //the B_kj panel for the current step

    summa_stats stats;    //filled in for 2b, reset every call
    int panel_count;
} summa_ctx;


int gemm_mpi_setup(const summa_grid * g, const gemm_opts * opts,
                   MPI_Comm comm, void ** ctx)
{
    *ctx = NULL;
    summa_ctx * c = (summa_ctx*)calloc(1, sizeof(summa_ctx));
    /* Agree on allocation failure before ANY rank enters Comm_split. A
     * local early return would leave the other ranks stuck in a collective. */
    int bad = !c || g->b <= 0 || g->p <= 0;
    if (g->b > 0 && ((size_t)g->b > (size_t)INT_MAX / (size_t)g->b ||
                    (size_t)g->b > SIZE_MAX / sizeof(float) / (size_t)g->b))
        bad = 1;
    if (!bad) {
        c->panel_count = g->b * g->b;
        const size_t bytes = (size_t)c->panel_count * sizeof(float);
        /* gemm.h requires aligned operands, including SUMMA receive panels. */
        if (posix_memalign((void **)&c->A_buf, 64, bytes) != 0) bad = 1;
        if (posix_memalign((void **)&c->B_buf, 64, bytes) != 0) bad = 1;
    }
    int any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, comm);
    if (any_bad) {
        if (c) { free(c->A_buf); free(c->B_buf); free(c); }
        return 1;
    }
    c->grid = *g;
    c->opts = *opts;
    c->row_comm = MPI_COMM_NULL;
    c->col_comm = MPI_COMM_NULL;
    /* Keys make communicator-local rank equal col (row_comm) or row
     * (col_comm), so k is the correct root in both broadcasts. */
    int rc = MPI_Comm_split(comm, g->row, g->col, &c->row_comm);
    if (rc != MPI_SUCCESS) { MPI_Abort(comm, rc); return 1; }
    rc = MPI_Comm_split(comm, g->col, g->row, &c->col_comm);
    if (rc != MPI_SUCCESS) { MPI_Abort(comm, rc); return 1; }

    *ctx = c;
    return 0;
}


void gemm_mpi(void * ctx, const float * A_ij, const float * B_ij, float * C_ij,
              MPI_Comm comm)
{
    summa_ctx * c = (summa_ctx*)ctx;
    memset(&c->stats, 0, sizeof c->stats);

    const int p = c->grid.p;
    const size_t bytes = (size_t)c->panel_count * sizeof(float);
    for (int k = 0; k < p; ++k) {
        /* Copy only at the roots; MPI_Bcast must not modify the caller's
         * read-only operands. Copying is part of total GEMM time, but is
         * deliberately outside the communication timer. */
        if (c->grid.col == k) memcpy(c->A_buf, A_ij, bytes);
        if (c->grid.row == k) memcpy(c->B_buf, B_ij, bytes);
        double t0 = MPI_Wtime();
        int rc = MPI_Bcast(c->A_buf, c->panel_count, MPI_FLOAT, k, c->row_comm);
        if (rc != MPI_SUCCESS) MPI_Abort(comm, rc);
        rc = MPI_Bcast(c->B_buf, c->panel_count, MPI_FLOAT, k, c->col_comm);
        if (rc != MPI_SUCCESS) MPI_Abort(comm, rc);
        c->stats.comm_seconds += MPI_Wtime() - t0;

        /* Logical flat-broadcast model: root sends p-1 whole-panel payloads.
         * This is a stated cost model, NOT a claim about Open MPI's internal
         * collective algorithm, protocol packets, or actual NIC traffic.
         * Each rank is root once per row and once per column per SUMMA:
         *   per rank: 2(p-1) sends, 8*b*b*(p-1) bytes (FP32)
         *   globally: 2*p*p*(p-1) sends, 8*N*N*(p-1) bytes.
         * No panel payload moves for p=1. */
        if (c->grid.col == k) c->stats.messages += p - 1;
        if (c->grid.row == k) c->stats.messages += p - 1;
        gemm(c->grid.b, c->A_buf, c->B_buf, C_ij, &c->opts);
    }
    c->stats.bytes_sent = c->stats.messages * (long long)bytes;
}


void gemm_mpi_stats(void * ctx, summa_stats * out)
{
    summa_ctx * c = (summa_ctx*)ctx;
    *out = c->stats;
}


void gemm_mpi_teardown(void * ctx)
{
    summa_ctx * c = (summa_ctx*)ctx;
    if (!c) return;
    if (c->row_comm != MPI_COMM_NULL) MPI_Comm_free(&c->row_comm);
    if (c->col_comm != MPI_COMM_NULL) MPI_Comm_free(&c->col_comm);
    free(c->A_buf);
    free(c->B_buf);
    free(c);
}
