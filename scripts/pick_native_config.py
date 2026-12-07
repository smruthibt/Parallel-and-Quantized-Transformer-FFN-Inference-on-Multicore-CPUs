#!/usr/bin/env python3
"""Step 21: the native FFN configurations GPT-2 runs with, chosen from step 20 on the same machine (D-72).

  python3 scripts/pick_native_config.py results/20_layer_cycle-<p>/layer_cycle.csv --model gpt2 --prompts 32,256 \
      --threads 16

A model's decode step calls its layers in turn with attention in between; step 20's cycle+gap mode does the
same with the FFN alone. Its fastest configuration per side (FP32, INT8) sets the kernels inside the model:
  small path (M = 1: decode)              the fastest configuration at M = 1
  large path (M > 1: prefill)             the fastest at M = the longest prompt (INT8: with the small path's
                                          weight placement, because one packed copy serves both paths)
Candidates are the configurations a GPT-2 process can run: OpenBLAS is left out (its own thread pool slowed
PyTorch's work 5x on the Mac, D-70) and so are interleaved pages (numactl would interleave the whole Python
process, attention and KV cache included), and only rows with the model's thread count count. The medians
are over step 20's processes, as in cycle_compare.py.
Prints "fp32 <config>" and "int8 <config>" in native_ffn's config syntax, then the chosen times as comments.
"""
import argparse
import csv
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cycle_compare import mode_of  # noqa: E402

RECIPE = 'wq=per_channel aq=asym agran=per_token'   # the accurate recipe, the only one step 20 runs
PLACE = {'first': 'main', 'block': 'block'}          # step 20 label placement -> native config place


def runnable_medians(rows, weights_substr, threads, mode='cycle+gap'):
    """{(M, side, place, variant, decomp, tile): median over processes} for runnable configurations."""
    per = defaultdict(list)
    for row in rows:
        if mode_of(row) != mode or weights_substr not in row['weights'] or int(row['threads']) != threads:
            continue
        side, place = row['label'].rsplit('_r', 1)[0].split('_', 1)
        if place not in PLACE or row['variant'] == 'openblas':
            continue
        per[(int(row['M']), side, place, row['variant'], row['decomp'], row['tile'])].append(float(row['median_ms']))
    return {k: st.median(v) for k, v in per.items()}


def fastest(meds, M, side, place=None):
    cands = {k: v for k, v in meds.items() if k[0] == M and k[1] == side and (place is None or k[2] == place)}
    if not cands:
        raise ValueError(f'no runnable {side} configuration at M={M} in the cycle+gap mode with these threads')
    return min(cands, key=cands.get)


def pick(meds, longest):
    """Chosen keys {(side, 'small'|'large'): (M, side, place, variant, decomp, tile)}."""
    keys = {('fp32', 'small'): fastest(meds, 1, 'fp32'), ('fp32', 'large'): fastest(meds, longest, 'fp32'),
            ('int8', 'small'): fastest(meds, 1, 'int8')}
    keys[('int8', 'large')] = fastest(meds, longest, 'int8', place=keys[('int8', 'small')][2])
    return keys


def path_config(key, prefix=''):
    _, _, _, variant, decomp, tile = key
    if variant == 'midterm_fp32':   # the midterm kernel has its own decomposition; its parameter is the tile
        return f'{prefix}variant={variant} {prefix}tile={tile}'
    return f'{prefix}variant={variant} {prefix}decomp={decomp}'


def config_strings(keys):
    fs, fl = keys[('fp32', 'small')], keys[('fp32', 'large')]
    fp32 = path_config(fs)
    if fl[3:] != fs[3:]:
        fp32 += ' split=1 ' + path_config(fl, 'large_')
    i_s, i_l = keys[('int8', 'small')], keys[('int8', 'large')]
    int8 = f'variant=opt_int8 decomp={i_s[4]} {RECIPE} place={PLACE[i_s[2]]}'
    if i_l[4] != i_s[4]:
        int8 += f' split=1 large_decomp={i_l[4]}'
    return fp32, int8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv')
    ap.add_argument('--model', default='gpt2', help='model directory name in the weights path, e.g. gpt2')
    ap.add_argument('--prompts', default='32,256', help='prompt lengths; the longest sets the large path')
    ap.add_argument('--threads', type=int, required=True, help="the model run's thread count")
    args = ap.parse_args()
    longest = max(int(p) for p in args.prompts.split(','))
    with open(args.csv, newline='') as f:
        meds = runnable_medians(csv.DictReader(f), f'/{args.model}/', args.threads)
    try:
        keys = pick(meds, longest)
    except ValueError as exc:
        ap.error(str(exc))
    fp32, int8 = config_strings(keys)
    print(f'fp32 {fp32}\nint8 {int8}')
    for (side, path), k in sorted(keys.items()):
        M, _, place, variant, decomp, tile = k
        print(f'# {side} {path:<5} M={M:<4} {meds[k]:.4f} ms  {variant} {decomp} {place}'
              + (f' tile{tile}' if tile not in ('0', '') else ''))


if __name__ == '__main__':
    main()
