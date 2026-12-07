#!/usr/bin/env python3
"""Step 19: best FP32 against best INT8 (accurate recipe) per eviction protocol, never pooled (D-67).

  python3 scripts/cold_protocol_compare.py results/19_cold_protocol-<p>/cold_protocol.csv [--repeats=N]

Labels are <fp32|int8>_<placement>_r<repeat>. A configuration is (weights, protocol, M, side, placement,
variant, decomp, tile, threads), where protocol = flush_mode:flush_place; its value is the median of its
per-process medians. "Best" is the fastest configuration of a side, as in step 13 (fair_compare.py).
Speedup = best FP32 / best INT8; its range is the ratio of those same two configurations inside each repeat
(so the median speedup always lies inside it). Missing or
duplicate measurements, warm rows, INT8 rows with another recipe and a side missing from a cell are errors.
"""
import argparse
import csv
import math
import statistics as st
from collections import defaultdict

PROTOCOL_ORDER = ['write:main', 'read:main', 'write:mapped', 'read:mapped', 'write:local', 'read:local']


def accurate_recipe(row):
    return row['wq'] == 'per_channel' and row['aq'] == 'asym' and row['agran'] == 'per_token'


def describe(cfg):
    place, variant, decomp, tile, threads = cfg
    text = f'{variant} {decomp} {place} t{threads}'
    return text + (f' tile{tile}' if tile not in ('0', '') else '')


def summarize(rows, repeats=None):
    cells = defaultdict(dict)  # configuration -> {repeat: median ms}
    for row in rows:
        try:
            side_place, rep = row['label'].rsplit('_r', 1)
            side, place = side_place.split('_', 1)
        except ValueError:
            raise ValueError(f"unexpected label {row['label']!r}") from None
        if side not in ('fp32', 'int8'):
            raise ValueError(f"unexpected label {row['label']!r}")
        if int(row['flush_mb']) <= 0 or row.get('flush_mode') not in ('write', 'read'):
            raise ValueError(f"expected cold rows with a flush mode: {row['label']}")
        if side == 'int8' and (row['variant'] != 'opt_int8' or not accurate_recipe(row)):
            raise ValueError(f"INT8 rows must be opt_int8 with the accurate recipe: {row['label']}")
        if side == 'fp32' and 'int8' in row['variant']:
            raise ValueError(f"FP32 label on an INT8 variant: {row['label']}")
        ms = float(row['median_ms'])
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"invalid latency in {row['label']}")
        protocol = f"{row['flush_mode']}:{row['flush_place']}"
        cfg = (row['weights'], protocol, int(row['M']), side,
               place, row['variant'], row['decomp'], row['tile'], int(row['threads']))
        if rep in cells[cfg]:
            raise ValueError(f'duplicate measurement: {cfg}, repeat {rep}')
        cells[cfg][rep] = ms
    if not cells:
        raise ValueError('no measurements')
    all_reps = sorted({rep for by in cells.values() for rep in by})
    if repeats is None:
        repeats = len(all_reps)
    for cfg, by in cells.items():
        if len(by) != repeats:
            raise ValueError(f'{cfg}: expected {repeats} processes, got {len(by)}')

    best = {}                                   # (weights, protocol, M, side) -> (ms, cfg)
    for cfg, by in cells.items():
        key, rest = cfg[:4], cfg[4:]
        value = st.median(by.values())
        if key not in best or value < best[key][0]:
            best[key] = (value, rest)

    order = {p: i for i, p in enumerate(PROTOCOL_ORDER)}
    protocols = sorted({k[1] for k in best}, key=lambda p: (order.get(p, len(order)), p))
    ratio = {}
    print('Cold, best FP32 vs best INT8 (accurate recipe) per eviction protocol (flush_mode:flush_place).')
    print(f'Median over {repeats} processes per configuration; speedup = FP32 / INT8; range = the same two configurations per repeat.')
    for weights in sorted({k[0] for k in best}):
        for protocol in protocols:
            Ms = sorted({k[2] for k in best if k[0] == weights and k[1] == protocol})
            if not Ms:
                continue
            print(f'\n== {weights}, {protocol}')
            hdr = (f"{'M':>4} {'FP32 ms':>9} {'INT8 ms':>9} {'speedup':>8} {'range':>13}   "
                   'best FP32 | best INT8')
            print(hdr)
            print('-' * len(hdr))
            for M in Ms:
                f32 = best.get((weights, protocol, M, 'fp32'))
                i8 = best.get((weights, protocol, M, 'int8'))
                if f32 is None or i8 is None:
                    raise ValueError(f'{weights} {protocol} M={M}: both FP32 and INT8 rows are required')
                f_by = cells[(weights, protocol, M, 'fp32') + f32[1]]
                i_by = cells[(weights, protocol, M, 'int8') + i8[1]]
                per_rep = [f_by[r] / i_by[r] for r in all_reps]
                ratio[(weights, protocol, M)] = f32[0] / i8[0]
                print(f'{M:>4} {f32[0]:9.4f} {i8[0]:9.4f} {f32[0] / i8[0]:8.2f} '
                      f'{min(per_rep):6.2f}-{max(per_rep):<6.2f}   {describe(f32[1])} | {describe(i8[1])}')
    print('\nSpeedup by protocol (FP32 / INT8):')
    for weights in sorted({k[0] for k in ratio}):
        present = [p for p in protocols if any(k[0] == weights and k[1] == p for k in ratio)]
        print(f'== {weights}')
        print(f"{'M':>4} " + ' '.join(f'{p:>12}' for p in present))
        for M in sorted({k[2] for k in ratio if k[0] == weights}):
            print(f'{M:>4} ' + ' '.join(f'{ratio[(weights, p, M)]:12.2f}' if (weights, p, M) in ratio else f"{'-':>12}"
                                        for p in present))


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
