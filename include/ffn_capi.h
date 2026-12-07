// C interface to ffn::FFNRunner, for other languages (Python ctypes: scripts/native_ffn.py; D-69).
//
// One handle = one FFN layer: its own copy of the FP32 weights (W1 [d_model, d_ff], W2 [d_ff, d_model],
// row-major, the GPT-2 Conv1D layout), the runner built from them (INT8 variants quantise and pack once,
// in ffn_create) and the per-handle settings that the C++ code keeps process-wide (decomposition, midterm
// tile), which ffn_run installs before every call. Calls must not overlap: the process-wide settings and
// the OpenMP thread count are shared by all handles.
//
// config: space-separated key=value pairs, all optional:
//   variant=opt_int8|parallel_fp32|midterm_fp32|openblas|serial_fp32|serial_int8|parallel_int8  (opt_int8)
//   decomp=auto|rows|tiles (auto)   tile=<midterm tile> (64)   kernel=auto|<kernel name> (auto)
//   wq=per_channel|per_tensor (per_channel)   aq=asym|sym (asym)   agran=per_token|per_tensor (per_token)
//   place=main|block|block_thp (main; packing uses the current OpenMP thread count)
//   release_fp32=0|1 (1: INT8 handles free their FP32 weight copy after packing; they never read it again)
//   split=<M> with large_variant=, large_decomp=, large_tile=: calls with M > split use these settings instead
//     (the "best configuration per M" of the benchmarks: e.g. parallel_fp32 at decode, openblas at prefill).
//     FP32 runners share the handle's one weight copy; an INT8 large_variant must equal variant, and then the
//     one packed runner serves both sizes with its own decomposition per call.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ffn_handle ffn_handle;

// Returns NULL on failure and writes the reason into err (if err_len > 0).
ffn_handle* ffn_create(const float* W1, const float* b1, const float* W2, const float* b2, int d_model, int d_ff,
                       int max_tokens, const char* config, char* err, int err_len);
// Y[M, d_model] = FFN(X[M, d_model]); 0 on success, -1 on a bad argument or an exception.
int ffn_run(ffn_handle* h, const float* X, int M, float* Y);
void ffn_destroy(ffn_handle* h);

double ffn_prep_ms(const ffn_handle* h);           // one-time quantisation + packing time
size_t ffn_resident_bytes(const ffn_handle* h);    // weights + metadata the handle keeps (workspace excluded)
size_t ffn_workspace_bytes(const ffn_handle* h);   // persistent per-call buffers (hidden activations etc.)
const char* ffn_describe(const ffn_handle* h);     // resolved settings, e.g. "opt_int8 kernel=x86_vnni512 ..."

void ffn_set_threads(int threads);                 // OpenMP (and OpenBLAS) threads for later calls
int ffn_get_threads(void);
const char* ffn_build_info(void);                  // compiler and flags of the library

#ifdef __cplusplus
}
#endif
