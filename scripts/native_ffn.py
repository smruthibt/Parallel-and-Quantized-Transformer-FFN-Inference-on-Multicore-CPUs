#!/usr/bin/env python3
"""The native C++ FFN inside a PyTorch GPT-2 (D-69).

Loads build/libffn.so or .dylib (`make lib`) through ctypes. NativeMLP replaces transformers' GPT2MLP:
its forward pass hands the hidden states to ffn_run, so attention, layer norms and the LM head stay
PyTorch and only the FFN is native. One handle per layer: it copies the layer's FP32 weights; an INT8
handle quantises and packs them once and then frees the FP32 copy, and patch_model drops PyTorch's own
MLP so its FP32 weights are freed as well.

  import torch                       # first: on macOS the library uses PyTorch's OpenMP runtime
  from native_ffn import NativeLib, CONFIGS, patch_model
  patch_model(model, NativeLib(), CONFIGS["int8"], max_tokens=1024)

Self-test, exits 1 if a tolerance is exceeded (GPT-2 small layer 6, the recorded FFN inputs):
  .venv/bin/python scripts/native_ffn.py --check
"""
import argparse
import ctypes
import os
import sys
import time

import torch  # noqa: F401  (must be imported before the library is loaded, see above)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Defaults, used when step 20 has not run on the machine (step 21 otherwise passes the configurations
# scripts/pick_native_config.py chooses from step 20's layer-cycling runs, D-72). FP32: the midterm kernel,
# tile 32 at decode and 64 above (the warm M = 1 winner of step 13 on turin and the cycled one on the Mac).
# OpenBLAS, the benchmarks' best FP32 at M >= 128, is left out: it brings its own thread pool into a process
# that already runs PyTorch's, and on the Mac it made prefill 5x slower than the midterm kernel (D-70).
# INT8: opt_int8, accurate recipe, column tiles.
CONFIGS = {
    "fp32": "variant=midterm_fp32 tile=32 split=1 large_tile=64",
    "int8": "variant=opt_int8 decomp=tiles wq=per_channel aq=asym agran=per_token",
}


def library_path():
    env = os.environ.get("FFN_LIB")
    if env:
        return env
    ext = "dylib" if sys.platform == "darwin" else "so"
    return os.path.join(ROOT, os.environ.get("FFN_BUILD", "build"), f"libffn.{ext}")


class NativeLib:
    def __init__(self, path=None):
        self.path = path or library_path()
        if not os.path.exists(self.path):
            sys.exit(f"{self.path} not found: build it with `make lib` (see Makefile)")
        L = ctypes.CDLL(self.path)
        fp, i, vp, cp = ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p
        L.ffn_create.argtypes = [fp, fp, fp, fp, i, i, i, cp, cp, i]
        L.ffn_create.restype = vp
        L.ffn_run.argtypes = [vp, fp, i, fp]
        L.ffn_run.restype = i
        L.ffn_destroy.argtypes = [vp]
        L.ffn_destroy.restype = None
        L.ffn_prep_ms.argtypes = [vp]
        L.ffn_prep_ms.restype = ctypes.c_double
        L.ffn_resident_bytes.argtypes = [vp]
        L.ffn_resident_bytes.restype = ctypes.c_size_t
        L.ffn_workspace_bytes.argtypes = [vp]
        L.ffn_workspace_bytes.restype = ctypes.c_size_t
        L.ffn_describe.argtypes = [vp]
        L.ffn_describe.restype = cp
        L.ffn_set_threads.argtypes = [i]
        L.ffn_set_threads.restype = None
        L.ffn_get_threads.argtypes = []
        L.ffn_get_threads.restype = i
        L.ffn_build_info.argtypes = []
        L.ffn_build_info.restype = cp
        self.L = L

    def set_threads(self, n):
        self.L.ffn_set_threads(int(n))

    def threads(self):
        return self.L.ffn_get_threads()

    def build_info(self):
        return self.L.ffn_build_info().decode()


class NativeMLP(torch.nn.Module):
    """Drop-in for GPT2MLP (c_fc -> gelu_new -> c_proj; dropout is a no-op in eval)."""

    def __init__(self, lib, mlp, config, max_tokens):
        super().__init__()
        W1 = mlp.c_fc.weight.detach().float().contiguous()    # [d_model, d_ff], Conv1D layout
        b1 = mlp.c_fc.bias.detach().float().contiguous()
        W2 = mlp.c_proj.weight.detach().float().contiguous()  # [d_ff, d_model]
        b2 = mlp.c_proj.bias.detach().float().contiguous()
        self.d_model, d_ff = W1.shape
        self.max_tokens = max_tokens
        self.lib = lib
        err = ctypes.create_string_buffer(512)
        self.h = lib.L.ffn_create(W1.data_ptr(), b1.data_ptr(), W2.data_ptr(), b2.data_ptr(), self.d_model, d_ff,
                                  max_tokens, config.encode(), err, len(err))
        if not self.h:
            raise RuntimeError(f"ffn_create failed: {err.value.decode()}")

    def describe(self):
        return self.lib.L.ffn_describe(self.h).decode()

    def prep_ms(self):
        return self.lib.L.ffn_prep_ms(self.h)

    def resident_bytes(self):
        return self.lib.L.ffn_resident_bytes(self.h)

    def workspace_bytes(self):
        return self.lib.L.ffn_workspace_bytes(self.h)

    def forward(self, hidden_states):
        shp = hidden_states.shape
        X = hidden_states.reshape(-1, shp[-1])
        if X.dtype != torch.float32 or not X.is_contiguous():
            X = X.float().contiguous()
        Y = torch.empty_like(X)
        for r0 in range(0, X.shape[0], self.max_tokens):  # rows are independent (per-token scales or FP32)
            m = min(self.max_tokens, X.shape[0] - r0)
            off = r0 * self.d_model * 4
            if self.lib.L.ffn_run(self.h, X.data_ptr() + off, m, Y.data_ptr() + off) != 0:
                raise RuntimeError("ffn_run failed")
        return Y.view(shp).to(hidden_states.dtype)

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.L.ffn_destroy(self.h)
            self.h = None


class Timed(torch.nn.Module):
    """Wraps a module and adds up the wall time of its forward calls (for the FFN share of a step)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.seconds = 0.0
        self.calls = 0

    def forward(self, x):
        t0 = time.perf_counter()
        y = self.inner(x)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return y


def patch_model(model, lib, config, max_tokens):
    """Replace every block's MLP by a NativeMLP; PyTorch's MLP (and its FP32 weights) is dropped."""
    natives = []
    for blk in model.transformer.h:
        natives.append(NativeMLP(lib, blk.mlp, config, max_tokens))
        blk.mlp = natives[-1]
    return natives


# ------------------------------------------------------------------------------------ self-test
def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def check(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from perplexity import HF_IDS, Int8MLP, read_ffna
    from transformers import GPT2LMHeadModel

    torch.set_num_threads(args.threads)
    lib = NativeLib()
    lib.set_threads(args.threads)
    print(f"# library {lib.path}\n# build {lib.build_info()}\n# threads torch {torch.get_num_threads()} "
          f"native {lib.threads()}")
    model = GPT2LMHeadModel.from_pretrained(HF_IDS["gpt2"], torch_dtype=torch.float32).eval()
    mlp = model.transformer.h[args.layer].mlp
    X = read_ffna(os.path.join(ROOT, f"data/gpt2/layer{args.layer}.ffna"))[0]
    emul = Int8MLP(mlp.c_fc.weight.detach(), mlp.c_fc.bias.detach(), mlp.c_proj.weight.detach(),
                   mlp.c_proj.bias.detach(), "int8:per_channel:asym:per_token")
    cfgs = {"fp32": args.fp32_config or CONFIGS["fp32"], "int8": args.int8_config or CONFIGS["int8"]}
    natives = {k: NativeMLP(lib, mlp, cfgs[k], max_tokens=X.shape[0]) for k in ("fp32", "int8")}
    for k, n in natives.items():
        print(f"# {k}: {n.describe()} prep {n.prep_ms():.1f} ms resident {n.resident_bytes() / 2**20:.2f} MiB")
    failures = 0
    with torch.inference_mode():
        for M in (1, 8, X.shape[0]):
            x = X[:M]
            ref = mlp(x)
            checks = [("native fp32 vs PyTorch MLP", natives["fp32"](x), ref, args.tol_fp32),
                      ("native int8 vs INT8 emulation", natives["int8"](x), emul(x), args.tol_int8)]
            for name, got, want, tol in checks:
                e = rel(got, want)
                ok = e <= tol
                failures += not ok
                print(f"M={M:<4} {name:<32} rel L2 {e:.2e}  (tolerance {tol:.0e}) {'ok' if ok else 'FAIL'}")
            print(f"M={M:<4} {'native int8 vs PyTorch MLP':<32} rel L2 {rel(natives['int8'](x), ref):.2e}  "
                  "(quantisation error, for information)")
    print("PASS" if failures == 0 else f"FAIL: {failures} check(s) above tolerance")
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="run the self-test")
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tol-fp32", type=float, default=1e-5, help="native FP32 against PyTorch (GELU rewrite only)")
    ap.add_argument("--tol-int8", type=float, default=5e-4,
                    help="native INT8 against the emulation (step 11 agreement: 1e-7 to 2.4e-4)")
    ap.add_argument("--fp32-config", help="native FP32 settings to check (default CONFIGS['fp32'])")
    ap.add_argument("--int8-config", help="native INT8 settings to check (default CONFIGS['int8'])")
    a = ap.parse_args()
    if not a.check:
        ap.print_help()
        sys.exit(0)
    sys.exit(check(a))
