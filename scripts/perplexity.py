#!/usr/bin/env python3
"""GPT-2 perplexity on WikiText-2 with every FFN replaced by an emulation of the C++ INT8 FFN (D-56).

The emulation follows src/quant.cpp and the opt_int8 pipeline step by step:
  weights   symmetric int8 in [-127, 127]; scale per output column (per_channel) or one per
            matrix (per_tensor): s = max|w| / 127 (1 if 0); q = clamp(round(w * (1/s)), -127, 127)
  acts      dynamic, from the GEMM's own input (X, then H), per token (row) or per tensor (all rows
            of the call = the whole evaluation window, i.e. prefill semantics):
              sym:  s = max|x| / 127,                 q = clamp(round(x * (1/s)), -127, 127)
              asym: s = (max(x,0) - min(x,0)) / 255,  z = clamp(lround(-128 - min/s), -128, 127),
                    q = clamp(round(x * (1/s)) + z, -128, 127)
  GEMM      acc = q_x @ q_w on integer-valued float32 (exact below 2^24; above, <= 6e-8 relative
            error -- five orders below the quantisation error), minus z * colsum(q_w) when asym
  epilogue  y = (s_x * s_w) * acc + b; GELU = x / (1 + exp(-2u)), the same rewrite of gelu_new as
            ffn::gelu_tanh
Rounding is half-to-even like std::nearbyint; lround (zero point) rounds half away from zero.
Attention, layer norms and the LM head stay FP32: only the FFNs are quantised (the project's scope).

Evaluation: WikiText-2 raw test split, joined with "\\n\\n" (as in the Hugging Face perplexity guide),
GPT-2 tokenizer, non-overlapping windows of --seq-len tokens (1024 = GPT-2's context; the protocol
of the GPTQ / SmoothQuant papers), the remainder dropped; perplexity = exp(mean NLL of all predicted
tokens).

  .venv/bin/python scripts/perplexity.py --model gpt2 --configs fp32,int8:per_channel:sym:per_tensor
  .venv/bin/python scripts/perplexity.py --model gpt2 --configs all --csv results/11_perplexity/ppl.csv
  .venv/bin/python scripts/perplexity.py --validate gpt2,gpt2-medium     # vs C++ dumps (step 10)
"""
import argparse
import csv
import hashlib
import math
import os
import struct
import sys
import time

import numpy as np
import torch

HF_IDS = {"gpt2": "openai-community/gpt2", "gpt2-medium": "openai-community/gpt2-medium"}
WIKITEXT = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
ALL_CONFIGS = [f"int8:{w}:{a}:{g}" for w in ("per_tensor", "per_channel") for a in ("sym", "asym")
               for g in ("per_tensor", "per_token")]


# ------------------------------------------------------------------------------ quantisation
def quant_weight(W, per_channel):
    """W [K, N] (Conv1D layout). Returns integer-valued float32 q, scale [N], colsum [N]."""
    amax = W.abs().amax(dim=0) if per_channel else W.abs().max().expand(W.shape[1])
    s = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(W * (1.0 / s)), -127, 127)
    return q, s, q.sum(dim=0)


def quant_act(X, asym, per_token):
    """X [M, K] float32. Returns integer-valued float32 q, scale [M, 1], zero point [M, 1]."""
    if per_token:
        mn, mx = X.amin(dim=1, keepdim=True), X.amax(dim=1, keepdim=True)
    else:
        mn, mx = X.min().reshape(1, 1), X.max().reshape(1, 1)
    if asym:
        mn, mx = torch.clamp(mn, max=0.0), torch.clamp(mx, min=0.0)
        s = torch.where(mx > mn, (mx - mn) / 255.0, torch.ones_like(mx))
        zz = -128.0 - mn.double() / s.double()
        z = torch.clamp(torch.sign(zz) * torch.floor(zz.abs() + 0.5), -128, 127).float()  # lround
        lo = -128
    else:
        amax = torch.maximum(mn.abs(), mx.abs())
        s = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        z = torch.zeros_like(s)
        lo = -127
    q = torch.clamp(torch.round(X * (1.0 / s)) + z, lo, 127)
    return q, s, z


def gelu(x):
    u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return x / (1.0 + torch.exp(-2.0 * u))


class Int8Linear:
    def __init__(self, W, b, per_channel, asym, per_token):
        self.q, self.s, self.colsum = quant_weight(W.float(), per_channel)
        self.b = b.float()
        self.asym, self.per_token = asym, per_token

    def __call__(self, X, act_gelu):
        qx, sx, zx = quant_act(X, self.asym, self.per_token)
        acc = qx @ self.q
        if self.asym:
            acc = acc - zx * self.colsum
        y = (sx * self.s) * acc + self.b
        return gelu(y) if act_gelu else y


class Int8MLP(torch.nn.Module):
    """Drop-in for transformers' GPT2MLP (c_fc -> gelu_new -> c_proj; dropout is a no-op in eval)."""

    def __init__(self, W1, b1, W2, b2, cfg):
        super().__init__()
        _, wq, aq, ag = cfg.split(":")
        args = (wq == "per_channel", aq == "asym", ag == "per_token")
        self.l1, self.l2 = Int8Linear(W1, b1, *args), Int8Linear(W2, b2, *args)

    def forward(self, hidden_states):
        shp = hidden_states.shape
        X = hidden_states.reshape(-1, shp[-1]).float()
        return self.l2(self.l1(X, True), False).reshape(shp).to(hidden_states.dtype)


# ---------------------------------------------------------------------------------- dataset
def wikitext_ids(tokenizer):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(repo_id=WIKITEXT[0], filename=WIKITEXT[1], repo_type="dataset")
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    return ids, path, hashlib.sha256(open(path, "rb").read()).hexdigest()


def perplexity(model, ids, seq_len, limit=None):
    n_win = ids.numel() // seq_len
    if limit:
        n_win = min(n_win, limit)
    nll, count = 0.0, 0
    with torch.inference_mode():
        for w in range(n_win):
            x = ids[w * seq_len:(w + 1) * seq_len].unsqueeze(0)
            out = model(x, labels=x)
            nll += out.loss.double().item() * (seq_len - 1)  # loss = mean over seq_len - 1 targets
            count += seq_len - 1
    return math.exp(nll / count), n_win, count


# ------------------------------------------------------------------------------ validation
def read_ffnw(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"FFNW0001"
        d, ff = struct.unpack("<ii", f.read(8))
        a = np.frombuffer(f.read(), dtype="<f4")
    o = 0
    parts = []
    for n in (d * ff, ff, ff * d, d):
        parts.append(torch.from_numpy(a[o:o + n].copy()))
        o += n
    W1, b1, W2, b2 = parts
    return d, ff, W1.reshape(d, ff), b1, W2.reshape(ff, d), b2


def read_ffna(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"FFNA0001"
        n, d = struct.unpack("<ii", f.read(8))
        a = np.frombuffer(f.read(), dtype="<f4")
    X = torch.from_numpy(a[:n * d].copy()).reshape(n, d)
    Y = torch.from_numpy(a[n * d:2 * n * d].copy()).reshape(n, d)
    return X, Y


def rel(a, b):
    return (a.double() - b.double()).norm().item() / b.double().norm().item()


def validate(models, dump_dir):
    """Python emulation vs the C++ opt_int8 outputs dumped by ffn_accuracy (step 10)."""
    print(f"{'model':<12} {'layer':>5} {'config':<36} {'py vs C++':>10} {'py vs fp32':>11} {'C++ vs fp32':>11}")
    worst = 0.0
    for model in models:
        layers = sorted(int(f[5:-5]) for f in os.listdir(f"data/{model}") if f.endswith(".ffnw"))
        for L in layers:
            d, ff, W1, b1, W2, b2 = read_ffnw(f"data/{model}/layer{L}.ffnw")
            X, _ = read_ffna(f"data/{model}/layer{L}.ffna")
            Yfp = gelu(X @ W1 + b1) @ W2 + b2
            for cfg in ALL_CONFIGS:
                _, wq, aq, ag = cfg.split(":")
                tag = f"w{'T' if wq == 'per_tensor' else 'C'}_a{aq}_{ag}"
                Yc = torch.from_numpy(np.fromfile(f"{dump_dir}/{model}_layer{L}_{tag}.f32", dtype="<f4")).reshape(X.shape)
                Yp = Int8MLP(W1, b1, W2, b2, cfg)(X)
                e = rel(Yp, Yc)
                worst = max(worst, e)
                print(f"{model:<12} {L:>5} {cfg:<36} {e:>10.2e} {rel(Yp, Yfp):>11.4e} {rel(Yc, Yfp):>11.4e}")
    print(f"\nworst relative difference Python emulation vs C++: {worst:.2e}")


# ------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(HF_IDS))
    ap.add_argument("--configs", default="fp32", help="comma list of fp32 | int8:<wq>:<aq>:<agran> | all")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--limit", type=int, help="evaluate only the first N windows (testing)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--csv", help="append one row per configuration")
    ap.add_argument("--validate", metavar="MODELS", help="comma list; compare with C++ dumps and exit")
    ap.add_argument("--dump-dir", default="data/acc_dumps")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    if args.validate:
        validate(args.validate.split(","), args.dump_dir)
        return
    if not args.model:
        sys.exit("--model is required")

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained(HF_IDS[args.model])
    ids, ds_path, ds_sha = wikitext_ids(tok)
    print(f"# dataset {WIKITEXT[0]}/{WIKITEXT[1]} sha256={ds_sha} tokens={ids.numel()}")
    print(f"# torch {torch.__version__} threads {torch.get_num_threads()} seq_len {args.seq_len}")
    configs = ["fp32"] + ALL_CONFIGS if args.configs == "all" else args.configs.split(",")
    base = GPT2LMHeadModel.from_pretrained(HF_IDS[args.model], torch_dtype=torch.float32).eval()
    orig = [blk.mlp for blk in base.transformer.h]
    new_file = args.csv and (not os.path.exists(args.csv) or os.path.getsize(args.csv) == 0)
    out = open(args.csv, "a", newline="") if args.csv else None
    wr = csv.writer(out) if out else None
    if new_file:
        wr.writerow(["model", "config", "wq", "aq", "agran", "seq_len", "windows", "tokens_scored", "perplexity",
                     "seconds", "dataset_sha256"])
    for cfg in configs:
        for blk, mlp in zip(base.transformer.h, orig):
            if cfg == "fp32":
                blk.mlp = mlp
            else:
                blk.mlp = Int8MLP(mlp.c_fc.weight.detach(), mlp.c_fc.bias.detach(), mlp.c_proj.weight.detach(),
                                  mlp.c_proj.bias.detach(), cfg)
        t0 = time.time()
        ppl, n_win, count = perplexity(base, ids, args.seq_len, args.limit)
        dt = time.time() - t0
        parts = cfg.split(":") + ["", "", ""]
        print(f"{args.model:<12} {cfg:<36} ppl {ppl:10.4f}  ({n_win} windows, {count} tokens, {dt:.0f} s)", flush=True)
        if wr:
            wr.writerow([args.model, cfg, parts[1], parts[2], parts[3], args.seq_len, n_win, count, f"{ppl:.6f}",
                         f"{dt:.1f}", ds_sha])
            out.flush()
    if out:
        out.close()


if __name__ == "__main__":
    main()
