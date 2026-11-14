#!/usr/bin/env python3
"""Export GPT-2 FFN (MLP) weights and captured FFN input/output activations.

For each requested layer L this writes two little-endian binary files:

  <out>/<model>/layer<L>.ffnw   FFN weights, GPT-2 Conv1D layout ([in, out], row-major)
      char[8]  "FFNW0001"
      int32    d_model, d_ff
      float32  W1[d_model * d_ff]    (mlp.c_fc.weight)
      float32  b1[d_ff]              (mlp.c_fc.bias)
      float32  W2[d_ff * d_model]    (mlp.c_proj.weight)
      float32  b2[d_model]           (mlp.c_proj.bias)

  <out>/<model>/layer<L>.ffna   captured activations from a real forward pass
      char[8]  "FFNA0001"
      int32    n_tokens, d_model
      float32  X[n_tokens * d_model] FFN input  (= ln_2 output)
      float32  Y[n_tokens * d_model] FFN output from PyTorch (before the residual add)

The FFN is applied independently to every token, so a benchmark with M tokens
uses the first M rows of X and compares against the first M rows of Y.

Usage:
  .venv/bin/python scripts/export_gpt2.py --model gpt2 --layers 0,6,11
  .venv/bin/python scripts/export_gpt2.py --model gpt2-medium            # default layers: first, middle, last
"""
import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np
import torch
from transformers import GPT2Model, GPT2TokenizerFast

HF_IDS = {
    "gpt2": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large": "openai-community/gpt2-large",
    "gpt2-xl": "openai-community/gpt2-xl",
}

# Fixed input text (public-domain prose: Dickens, Austen, Melville) so that
# captured activations are reproducible. Must tokenise to >= --tokens tokens.
TEXT = (
    "It was the best of times, it was the worst of times, it was the age of wisdom, "
    "it was the age of foolishness, it was the epoch of belief, it was the epoch of "
    "incredulity, it was the season of Light, it was the season of Darkness, it was "
    "the spring of hope, it was the winter of despair, we had everything before us, "
    "we had nothing before us, we were all going direct to Heaven, we were all going "
    "direct the other way. "
    "It is a truth universally acknowledged, that a single man in possession of a good "
    "fortune, must be in want of a wife. However little known the feelings or views of "
    "such a man may be on his first entering a neighbourhood, this truth is so well "
    "fixed in the minds of the surrounding families, that he is considered as the "
    "rightful property of some one or other of their daughters. "
    "Call me Ishmael. Some years ago, never mind how long precisely, having little or "
    "no money in my purse, and nothing particular to interest me on shore, I thought I "
    "would sail about a little and see the watery part of the world. It is a way I have "
    "of driving off the spleen and regulating the circulation. Whenever I find myself "
    "growing grim about the mouth; whenever it is a damp, drizzly November in my soul; "
    "whenever I find myself involuntarily pausing before coffin warehouses, and bringing "
    "up the rear of every funeral I meet; and especially whenever my hypos get such an "
    "upper hand of me, that it requires a strong moral principle to prevent me from "
    "deliberately stepping into the street, and methodically knocking people's hats off, "
    "then, I account it high time to get to sea as soon as I can."
)


def parse_layers(spec, n_layer):
    if spec is None:
        return sorted({0, n_layer // 2, n_layer - 1})
    layers = sorted({int(s) for s in spec.split(",") if s.strip()})
    for l in layers:
        if not 0 <= l < n_layer:
            sys.exit(f"layer {l} out of range [0, {n_layer})")
    return layers


def write_weights(path, mlp):
    w1 = mlp.c_fc.weight.detach().float().contiguous().numpy()    # [d_model, d_ff]
    b1 = mlp.c_fc.bias.detach().float().contiguous().numpy()
    w2 = mlp.c_proj.weight.detach().float().contiguous().numpy()  # [d_ff, d_model]
    b2 = mlp.c_proj.bias.detach().float().contiguous().numpy()
    d_model, d_ff = w1.shape
    assert w2.shape == (d_ff, d_model), (w1.shape, w2.shape)
    with open(path, "wb") as f:
        f.write(b"FFNW0001")
        f.write(struct.pack("<ii", d_model, d_ff))
        for a in (w1, b1, w2, b2):
            f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
    return d_model, d_ff


def write_acts(path, x, y):
    n, d = x.shape
    with open(path, "wb") as f:
        f.write(b"FFNA0001")
        f.write(struct.pack("<ii", n, d))
        f.write(np.ascontiguousarray(x, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(y, dtype="<f4").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt2", choices=sorted(HF_IDS))
    ap.add_argument("--layers", default=None, help="comma-separated layer indices (default: first,middle,last)")
    ap.add_argument("--tokens", type=int, default=256, help="number of captured tokens (default 256)")
    ap.add_argument("--out", default="data", help="output directory (default: data)")
    args = ap.parse_args()

    torch.manual_seed(0)
    tok = GPT2TokenizerFast.from_pretrained(HF_IDS[args.model])
    model = GPT2Model.from_pretrained(HF_IDS[args.model], torch_dtype=torch.float32)
    model.eval()

    n_layer = model.config.n_layer
    layers = parse_layers(args.layers, n_layer)
    act = getattr(model.config, "activation_function", "?")
    if act != "gelu_new":
        print(f"warning: activation_function={act}; the C++ code implements gelu_new (tanh approximation)")

    ids = tok(TEXT, return_tensors="pt")["input_ids"]
    if ids.shape[1] < args.tokens:
        sys.exit(f"text has only {ids.shape[1]} tokens; need {args.tokens}")
    ids = ids[:, : args.tokens]

    captured = {}

    def make_hook(layer):
        def hook(_module, inputs, output):
            captured[layer] = (inputs[0][0].detach().float().numpy().copy(),
                               output[0].detach().float().numpy().copy())
        return hook

    handles = [model.h[l].mlp.register_forward_hook(make_hook(l)) for l in layers]
    with torch.no_grad():
        model(ids)
    for h in handles:
        h.remove()

    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)
    meta = {
        "model": args.model,
        "hf_id": HF_IDS[args.model],
        "n_layer": n_layer,
        "layers": layers,
        "n_tokens": int(ids.shape[1]),
        "text_sha256": hashlib.sha256(TEXT.encode()).hexdigest(),
        "torch": torch.__version__,
        "activation_function": act,
    }
    for l in layers:
        d_model, d_ff = write_weights(os.path.join(out_dir, f"layer{l}.ffnw"), model.h[l].mlp)
        x, y = captured[l]
        write_acts(os.path.join(out_dir, f"layer{l}.ffna"), x, y)
        absx = np.abs(x)
        print(f"{args.model} layer {l:2d}: d_model={d_model} d_ff={d_ff} tokens={x.shape[0]} "
              f"|x|max={absx.max():.2f} |x|p99.9={np.quantile(absx, 0.999):.2f} "
              f"(max/p99.9 ratio {absx.max() / np.quantile(absx, 0.999):.1f}x)")
        meta.setdefault("d_model", d_model)
        meta.setdefault("d_ff", d_ff)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {len(layers)} layer(s) to {out_dir}")


if __name__ == "__main__":
    main()
