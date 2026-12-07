#!/usr/bin/env python3
"""Aggregate step 17 without pooling different flush protocols or warm-up counts."""
import argparse
import csv
import math
import statistics as st
from collections import defaultdict


def summarize(rows, repeats):
    rows = list(rows)
    if repeats is None:
        repeats = len({r['label'].rsplit('_r', 1)[1] for r in rows})
    cells = defaultdict(list)
    seen = set()
    for row in rows:
        placement, repeat = row['label'].rsplit('_r', 1)
        flush_place = row.get('flush_place', 'main') if row['flush_mode'] != 'none' else 'none'
        key = (row['weights'], int(row['threads']), int(row['warmup']), placement, flush_place, row['flush_mode'])
        identity = (key, repeat)
        if identity in seen:
            raise ValueError(f'duplicate measurement: {identity}')
        seen.add(identity)
        if int(row['M']) != 1 or row['variant'] != 'opt_int8':
            raise ValueError('expected M=1 opt_int8 measurements')
        values = tuple(float(row[f]) for f in ('median_ms', 't_gemm1', 't_gemm2', 't_quant_x', 't_quant_h'))
        if not all(math.isfinite(v) and v >= 0 for v in values) or values[0] == 0:
            raise ValueError(f'invalid timing: {identity}')
        cells[key].append(values)
    if not cells:
        raise ValueError('no measurements')
    print('M=1 opt_int8, tiles. Median across process medians (milliseconds).')
    print('Read flush changes eviction traffic; it is not a full-model decode measurement.')
    print(f"{'threads':>7} {'warmup':>7} {'placement':<12} {'flush_place':<11} {'flush':<6} {'n':>3} {'total':>10} {'gemm1':>10} {'gemm2':>10} {'quantX':>10} {'quantH':>10} {'min':>10} {'max':>10}")
    medians = {}
    for key, values in sorted(cells.items()):
        if len(values) != repeats:
            raise ValueError(f'{key}: expected {repeats} processes, got {len(values)}')
        med = tuple(st.median(v[i] for v in values) for i in range(5))
        medians[key] = med[0]
        print(f'{key[1]:7d} {key[2]:7d} {key[3]:<12} {key[4]:<11} {key[5]:<6} {len(values):3d} '
              + ' '.join(f'{v:10.6f}' for v in med)
              + f' {min(v[0] for v in values):10.6f} {max(v[0] for v in values):10.6f}')
    print('\nWrite/read ratio (>1 means repeated write-touch eviction is slower):')
    for key, value in sorted(medians.items()):
        if key[-1] == 'write' and key[:-1] + ('read',) in medians:
            print(f'{key[0]} T={key[1]} warmup={key[2]} {key[3]} flush_place={key[4]}: '
                  f'{value / medians[key[:-1] + ("read",)]:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('--repeats', type=int, help='expected processes per cell; otherwise inferred from labels')
    args = parser.parse_args()
    try:
        with open(args.csv, newline='') as f:
            summarize(csv.DictReader(f), args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
