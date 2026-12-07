#!/usr/bin/env python3
"""Step 20: best FP32 and best INT8 per eviction mode, and which cold protocol matches layer cycling (D-71).

  python3 scripts/cycle_compare.py results/20_layer_cycle-<p>/layer_cycle.csv [--repeats=N]

Mode of a row: "warm" (no flush, one layer), "cycle" (--cycle=L), "cycle+gap" (--cycle=L --cycle-gap-mb=N) or
the eviction protocol flush_mode:flush_place. A configuration is (weights, mode, M, side, placement, variant,
decomp, tile, threads); its value is the median of its per-process medians (in cycle modes each process
median pools every call of every layer). "Best" is the fastest configuration of a side, as in steps 13 and
19. Missing or duplicate measurements, INT8 rows with another recipe and a side missing from a cell are errors.
The last block names, per M and side, the protocol whose time is closest (in ratio) to cycle+gap, the mode
closest to a model's decode step.
"""
import argparse
import csv
import math
import statistics as st
from collections import defaultdict

MODE_ORDER = ['warm', 'cycle', 'cycle+gap', 'write:main', 'read:main', 'write:mapped', 'read:mapped',
              'write:local', 'read:local']


def mode_of(row):
    flush = int(row['flush_mb'])
    cycle = int(row.get('cycle_layers') or 1)
    gap = int(row.get('cycle_gap_mb') or 0)
    if flush > 0:
        return f"{row['flush_mode']}:{row['flush_place']}"
    if cycle > 1:
        return 'cycle+gap' if gap > 0 else 'cycle'
    return 'warm'


def summarize(rows, repeats=None):
    cells = defaultdict(dict)       # configuration -> {repeat: median ms}
    shape = {}                      # weights -> (cycle layers, gap MB) seen
    for row in rows:
        try:
            side_place, rep = row['label'].rsplit('_r', 1)
            side, place = side_place.split('_', 1)
        except ValueError:
            raise ValueError(f"unexpected label {row['label']!r}") from None
        if side not in ('fp32', 'int8'):
            raise ValueError(f"unexpected label {row['label']!r}")
        if side == 'int8' and (row['variant'] != 'opt_int8' or (row['wq'], row['aq'], row['agran']) !=
                               ('per_channel', 'asym', 'per_token')):
            raise ValueError(f"INT8 rows must be opt_int8 with the accurate recipe: {row['label']}")
        if side == 'fp32' and 'int8' in row['variant']:
            raise ValueError(f"FP32 label on an INT8 variant: {row['label']}")
        ms = float(row['median_ms'])
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"invalid latency in {row['label']}")
        mode = mode_of(row)
        if mode.startswith('cycle'):
            c = shape.setdefault(row['weights'], [None, 0])
            c[0] = int(row['cycle_layers'])
            c[1] = max(c[1], int(row.get('cycle_gap_mb') or 0))
        cfg = (row['weights'], mode, int(row['M']), side, place, row['variant'], row['decomp'], row['tile'],
               int(row['threads']))
        if rep in cells[cfg]:
            raise ValueError(f'duplicate measurement: {cfg}, repeat {rep}')
        cells[cfg][rep] = ms
    if not cells:
        raise ValueError('no measurements')
    if repeats is None:
        repeats = len({rep for by in cells.values() for rep in by})
    for cfg, by in cells.items():
        if len(by) != repeats:
            raise ValueError(f'{cfg}: expected {repeats} processes, got {len(by)}')

    best = {}                       # (weights, mode, M, side) -> (ms, configuration)
    for cfg, by in cells.items():
        key, value = cfg[:4], st.median(by.values())
        if key not in best or value < best[key][0]:
            best[key] = (value, cfg[4:])

    order = {m: i for i, m in enumerate(MODE_ORDER)}
    print('Best FP32 and best INT8 (accurate recipe) per eviction mode: median over '
          f'{repeats} processes per configuration, ms per FFN call; x = FP32 / INT8.')
    for weights in sorted({k[0] for k in best}):
        modes = sorted({k[1] for k in best if k[0] == weights}, key=lambda m: (order.get(m, len(order)), m))
        layers, gap = shape.get(weights, (None, 0))
        print(f'\n== {weights}' + (f' (cycle: {layers} layers; gap: {gap} MB per layer)' if layers else ''))
        print(f"{'M':>4} {'':>4} " + ' '.join(f'{m:>11}' for m in modes))
        for M in sorted({k[2] for k in best if k[0] == weights}):
            vals = {}
            for side in ('fp32', 'int8'):
                vals[side] = [best.get((weights, m, M, side), (math.nan,))[0] for m in modes]
                print(f"{M:>4} {side:>4} " + ' '.join(f'{v:11.4f}' for v in vals[side]))
            for m in modes:
                if (weights, m, M, 'fp32') in best and (weights, m, M, 'int8') not in best or \
                        (weights, m, M, 'int8') in best and (weights, m, M, 'fp32') not in best:
                    raise ValueError(f'{weights} {m} M={M}: both FP32 and INT8 rows are required')
            print(f"{M:>4} {'x':>4} " + ' '.join(f'{f / i:11.2f}' for f, i in zip(vals['fp32'], vals['int8'])))
        target = 'cycle+gap' if 'cycle+gap' in modes else 'cycle' if 'cycle' in modes else None
        protos = [m for m in modes if ':' in m]
        if target and protos:
            print(f'Closest protocol to {target} (ratio protocol / {target}; speedup under it against {target}):')
            for M in sorted({k[2] for k in best if k[0] == weights}):
                parts = []
                for side in ('fp32', 'int8'):
                    ref = best[(weights, target, M, side)][0]
                    p = min(protos, key=lambda m: abs(math.log(best[(weights, m, M, side)][0] / ref)))
                    parts.append(f'{side} {p} {best[(weights, p, M, side)][0] / ref:.2f}')
                xs = {m: best[(weights, m, M, 'fp32')][0] / best[(weights, m, M, 'int8')][0] for m in protos + [target]}
                p = min(protos, key=lambda m: abs(math.log(xs[m] / xs[target])))
                parts.append(f'speedup {p} {xs[p]:.2f} vs {xs[target]:.2f}')
                print(f'{M:>4}   ' + ';  '.join(parts))
    print('\nBest configuration per cell (placement, variant, decomposition, tile, threads):')
    for (weights, mode, M, side), (_, cfg) in sorted(best.items(), key=lambda kv: (
            kv[0][0], order.get(kv[0][1], 99), kv[0][2], kv[0][3])):
        place, variant, decomp, tile, threads = cfg
        print(f'  {weights} {mode:<11} M={M:<4} {side}: {variant} {decomp} {place} t{threads}'
              + (f' tile{tile}' if tile not in ('0', '') else ''))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('--repeats', type=int, help='expected processes per configuration; otherwise inferred')
    args = parser.parse_args()
    try:
        with open(args.csv, newline='') as f:
            summarize(csv.DictReader(f), args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
