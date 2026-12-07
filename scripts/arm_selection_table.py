#!/usr/bin/env python3
"""Summarize paired, alternating-order SDOT/SMMLA processes from step 16."""
import argparse
import csv
import math
import statistics as st
from collections import defaultdict


def summarize(rows, repeats):
    rows = list(rows)
    if repeats is None:
        repeats = len({r['label'] for r in rows})
    pairs = defaultdict(dict)
    for row in rows:
        key = (row['weights'], int(row['M']), int(row['threads']), row['label'])
        kernel = row['kernel']
        if kernel not in ('neon_dot', 'neon_i8mm'):
            raise ValueError(f'unexpected kernel {kernel}')
        if kernel in pairs[key]:
            raise ValueError(f'duplicate measurement: {key}, {kernel}')
        value = float(row['median_ms'])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'invalid latency: {key}')
        pairs[key][kernel] = value
    cells = defaultdict(list)
    for key, pair in pairs.items():
        if len(pair) != 2:
            raise ValueError(f'incomplete kernel pair: {key}')
        cells[key[:3]].append(pair)
    if not cells:
        raise ValueError('no measurements')
    print('Paired SMMLA / SDOT latency ratios: >1 favors SDOT. Each sample is a separate process median.')
    print('macOS does not pin threads. Load is recorded; these measurements do not establish ARM-server behavior.')
    print(f"{'weights':<36} {'M':>4} {'thr':>3} {'n':>3} {'SDOT ms':>10} {'SMMLA ms':>10} {'ratio':>7} {'min':>7} {'max':>7}")
    by_threads = defaultdict(list)
    for key, values in sorted(cells.items()):
        if len(values) != repeats:
            raise ValueError(f'{key}: expected {repeats} pairs, got {len(values)}')
        ratios = [v['neon_i8mm'] / v['neon_dot'] for v in values]
        median = st.median(ratios)
        by_threads[key[2]].append(median)
        print(f'{key[0]:<36} {key[1]:4d} {key[2]:3d} {len(values):3d} '
              f"{st.median(v['neon_dot'] for v in values):10.6f} "
              f"{st.median(v['neon_i8mm'] for v in values):10.6f} "
              f'{median:7.3f} {min(ratios):7.3f} {max(ratios):7.3f}')
    for threads, ratios in sorted(by_threads.items()):
        geo = math.exp(st.mean(math.log(r) for r in ratios))
        print(f'T={threads}: geometric mean of cell median ratios {geo:.3f}; '
              f'SDOT faster in {sum(r > 1 for r in ratios)}/{len(ratios)} cells')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('--repeats', type=int, help='expected pairs per cell; otherwise inferred from labels')
    args = parser.parse_args()
    try:
        with open(args.csv, newline='') as f:
            summarize(csv.DictReader(f), args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
