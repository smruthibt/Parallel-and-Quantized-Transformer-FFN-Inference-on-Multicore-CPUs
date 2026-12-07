#!/usr/bin/env python3
"""Step 21: end-to-end GPT-2 table: latency, memory, quality, and predicted vs measured speedup (D-70).

  python3 scripts/e2e_table.py results/21_e2e_gpt2-<p>/ [--layer-csv results/20_layer_cycle-<p>/layer_cycle.csv]

Reads e2e_<config>_r<repeat>.json (timing processes) and ppl_<config>.json (perplexity processes) written by
scripts/e2e_gpt2.py. Every value is the median over the repeats (processes) of that process's own median.

Prediction (Amdahl): a model step whose FFN share of time is f, with the FFN made s times faster, is
1 / ((1 - f) + f / s) times faster. Two predictions per phase:
  in-model   f = the baseline's FFN share and s = baseline FFN time / INT8 FFN time, both measured inside the
             model (the FFN calls are timed in the same runs);
  isolated   f = native FP32's FFN share, s = the FFN-only FP32 / INT8 speedup in step 20's cycle+gap mode of
             the kernels the model runs (pick_native_config.py: its small path at M = 1 for decode, its large
             path at M = P for a prompt of P tokens), against native FP32.
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pick_native_config import config_strings, pick, runnable_medians  # noqa: E402

CONFIGS = ['stock', 'fp32', 'int8']


def amdahl(f, s):
    return 1.0 / ((1.0 - f) + f / s)


def isolated_speedups(path, model, longest, threads):
    """FP32 / INT8 per M in step 20's cycle+gap mode for the kernels pick_native_config.py chooses (small path
    at M = 1, large path above), and those kernels' config strings."""
    with open(path, newline='') as f:
        meds = runnable_medians(csv.DictReader(f), f'/{model}/', threads)
    keys = pick(meds, longest)
    out = {}
    for M in sorted({k[0] for k in meds}):
        path_ = 'small' if M == 1 else 'large'
        f, i = (M, 'fp32') + keys[('fp32', path_)][2:], (M, 'int8') + keys[('int8', path_)][2:]
        if f in meds and i in meds:
            out[M] = meds[f] / meds[i]
    return out, dict(zip(('fp32', 'int8'), config_strings(keys)))


def load(path):
    """Timing runs {config: [records]}, perplexity runs {config: record}, the configurations present (in CONFIGS
    order) and the prompt lengths; exits when the runs are incomplete or inconsistent."""
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(path, 'e2e_*_r*.json'))):
        rec = json.load(open(f))
        runs[rec['config']].append(rec)
    ppl = {}
    for f in glob.glob(os.path.join(path, 'ppl_*.json')):
        rec = json.load(open(f))
        ppl[rec['config']] = rec
    configs = [c for c in CONFIGS if c in runs]
    if 'stock' not in runs or not configs:
        sys.exit('need e2e_stock_r*.json and at least one other configuration')
    n = {c: len(runs[c]) for c in configs}
    if len(set(n.values())) != 1:
        sys.exit(f'unequal numbers of processes per configuration: {n}')
    first = runs['stock'][0]
    prompts = sorted(first['prompts'], key=int)
    for c in configs:
        for r in runs[c]:
            if sorted(r['prompts'], key=int) != prompts or r['model'] != first['model'] or r['threads'] != first['threads']:
                sys.exit(f'{c}: runs differ in prompts, model or threads')
    return runs, ppl, configs, prompts


def median_of(runs, c, P, key):
    """Median over the processes of configuration c of one per-process summary value for prompt length P."""
    return st.median(r['prompts'][P]['summary'][key] for r in runs[c])


def predictions(runs, configs, prompts, iso):
    """The Amdahl comparison, one dict per (phase, prompt, baseline, kind): FFN share f, FFN speedup s,
    predicted 1 / ((1 - f) + f / s) and the measured whole-model speedup of INT8 over the baseline."""
    rows = []
    if 'int8' not in configs:
        return rows
    for P in prompts:
        for phase, key, share, M in (('prefill', 'prefill_ms', 'prefill_ffn_share', int(P)),
                                     ('decode', 'decode_ms_median', 'decode_ffn_share', 1)):
            if phase == 'prefill':
                ffn = {c: median_of(runs, c, P, share) * median_of(runs, c, P, key) for c in configs}
            else:
                ffn = {c: median_of(runs, c, P, 'decode_ffn_ms_per_token') for c in configs}
            for base in ('stock', 'fp32'):
                if base not in configs:
                    continue
                f = median_of(runs, base, P, share)
                measured = median_of(runs, base, P, key) / median_of(runs, 'int8', P, key)
                common = dict(phase=phase, P=int(P), M=M, baseline=base, f=f, measured=measured)
                s = ffn[base] / ffn['int8']
                rows.append(dict(common, kind='in-model', s=s, predicted=amdahl(f, s)))
                if base == 'fp32' and M in iso:
                    rows.append(dict(common, kind='isolated', s=iso[M], predicted=amdahl(f, iso[M])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--layer-csv', help='step 20 CSV of the same machine, for the isolated prediction')
    args = ap.parse_args()

    runs, ppl, configs, prompts = load(args.dir)
    n = {c: len(runs[c]) for c in configs}
    first = runs['stock'][0]

    def med(c, P, key):
        return median_of(runs, c, P, key)

    print(f"GPT-2 end to end: model {first['model']}, {first['threads']} threads, host {first['host']}, "
          f"torch {first['torch']}; {n['stock']} processes per configuration, each {first['warmup']} warm-up + "
          f"{first['runs']} timed runs of prefill + {first['gen']} decode steps; medians over processes.")
    for c in configs:
        if c != 'stock':
            print(f"  {c}: {runs[c][0].get('native_describe', '')}")

    print('\nLatency (ms): prefill = one call on the P prompt tokens; decode = one generated token with the KV cache')
    hdr = f"{'config':<7}" + ''.join(f"{'P=' + P + ' prefill':>16}{'decode med':>12}{'p95':>9}{'x prefill':>11}{'x decode':>10}"
                                     for P in prompts)
    print(hdr)
    for c in configs:
        line = f'{c:<7}'
        for P in prompts:
            pf, dm, dp = med(c, P, 'prefill_ms'), med(c, P, 'decode_ms_median'), med(c, P, 'decode_ms_p95')
            line += (f'{pf:16.2f}{dm:12.3f}{dp:9.3f}{med("stock", P, "prefill_ms") / pf:11.2f}'
                     f'{med("stock", P, "decode_ms_median") / dm:10.2f}')
        print(line)
    print('x = stock time / this configuration\'s time')

    def rest_ms(c, P):  # decode time per token outside the FFN calls: per run, median over runs, then over processes
        return 1e3 * st.median(st.median((sum(g['step_s']) - g['ffn_decode_s']) / len(g['step_s'])
                                         for g in r['prompts'][P]['runs']) for r in runs[c])

    print('\nFFN share of the step (FFN calls timed inside the model); per decode step (ms, all layers): FFN time and\n'
          'the time outside the FFN (attention, layer norms, embeddings, LM head, Python), which Amdahl assumes fixed')
    print(f"{'config':<7}" + ''.join(f"{'P=' + P + ' prefill FFN':>20}{'decode FFN':>12}{'FFN ms/token':>14}{'rest ms':>9}"
                                     for P in prompts))
    for c in configs:
        print(f'{c:<7}' + ''.join(f"{med(c, P, 'prefill_ffn_share'):20.0%}{med(c, P, 'decode_ffn_share'):12.0%}"
                                   f"{med(c, P, 'decode_ffn_ms_per_token'):14.3f}{rest_ms(c, P):9.2f}" for P in prompts))

    iso = {}
    if args.layer_csv:
        iso, picked = isolated_speedups(args.layer_csv, first['model'], max(int(P) for P in prompts),
                                        first['threads'])
        for c in ('fp32', 'int8'):
            if c in configs and runs[c][0].get('native_config') != picked[c]:
                print(f"\nnote: the model's {c} kernels differ from step 20's picks ({picked[c]}); the isolated "
                      'prediction below uses the picks')
    print('\nPredicted against measured whole-model speedup of INT8 (Amdahl, see the header of this script)')
    print(f"{'phase':<14}{'baseline':>9}{'FFN share':>11}{'FFN speedup':>13}{'predicted':>11}{'measured':>10}")
    last = None
    for row in predictions(runs, configs, prompts, iso):
        label = f"{row['phase']} P={row['P']}" if (row['phase'], row['P']) != last else ''
        last = (row['phase'], row['P'])
        note = '(in-model)' if row['kind'] == 'in-model' else f"(isolated: step 20 cycle+gap, M={row['M']})"
        print(f"{label:<14}{row['baseline']:>9}{row['f']:11.0%}{row['s']:13.2f}{row['predicted']:11.2f}"
              f"{row['measured']:10.2f}   {note}")

    print('\nMemory (MiB): FFN weights held, native workspace, other parameters; process private memory at start, after\n'
          'setup and after the timed runs (medians over processes); prep = building the native weights (INT8: packing)')
    print(f"{'config':<7}{'FFN weights':>13}{'workspace':>11}{'other':>9}{'start':>8}{'setup':>8}{'after runs':>12}{'prep ms':>9}")
    for c in configs:
        r0 = runs[c][0]
        print(f"{c:<7}{r0['ffn_weight_bytes'] / 2**20:13.1f}{r0['native_workspace_bytes'] / 2**20:11.1f}"
              f"{r0['other_param_bytes'] / 2**20:9.1f}{st.median(r['rss_start_mib'] for r in runs[c]):8.0f}"
              f"{st.median(r['rss_setup_mib'] for r in runs[c]):8.0f}{st.median(r['rss_after_runs_mib'] for r in runs[c]):12.0f}"
              f"{st.median(r['prep_ms'] for r in runs[c]):9.0f}")

    print('\nProcess after the runs: OS threads (median over processes) and the OpenMP runtimes loaded (D-73)')
    for c in configs:
        rs = [r for r in runs[c] if 'os_threads' in r]
        if rs:
            libs = sorted({os.path.basename(x) for r in rs for x in r['omp_runtimes']})
            print(f"{c:<7}{st.median(r['os_threads'] for r in rs):5.0f} threads   {', '.join(libs) or '(none found)'}")

    print('\nQuality: WikiText-2 perplexity; generated tokens (greedy, first timed run) that match stock before the first\n'
          'difference, and stock\'s gap between its best and second-best logit at that token (a small gap is a near-tie)')
    print(f"{'config':<7}{'perplexity':>11}{'windows':>9}" + ''.join(f"{'P=' + P + ' tokens as stock':>30}" for P in prompts))
    for c in configs:
        p = ppl.get(c)
        line = f"{c:<7}{p['perplexity'] if p else math.nan:11.4f}{p['ppl_windows'] if p else 0:9d}"
        for P in prompts:
            a = runs[c][0]['prompts'][P]['summary']['tokens']
            sb = runs['stock'][0]['prompts'][P]['summary']
            b = sb['tokens']
            first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            if first_diff is None:
                note = f'{len(b)}/{len(b)}'
            else:
                note = f'{first_diff}/{len(b)}'
                if 'margins' in sb:
                    note += f' (gap {sb["margins"][first_diff]:.2f})'
            line += f'{note:>30}'
        print(line)


if __name__ == '__main__':
    main()
