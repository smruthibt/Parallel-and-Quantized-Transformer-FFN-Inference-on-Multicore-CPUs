#!/usr/bin/env python3
"""Regression checks for the benchmark's eviction controls and CSV compatibility.

Usage: python3 scripts/test_bench_cli.py /path/to/ffn_bench
"""
import csv
import pathlib
import platform
import subprocess
import sys
import tempfile


def main():
    binary = str(pathlib.Path(sys.argv[1]).resolve())
    base = [binary, '--synthetic=64,256', '--variants=opt_int8', '--tokens=1,8',
            '--threads=1', '--reps=3', '--warmup=2', '--stages']
    with tempfile.TemporaryDirectory(prefix='ffn-cli-test-') as tmp:
        output = pathlib.Path(tmp) / 'timings.csv'
        for mode in ('write', 'read'):
            subprocess.run(base + ['--flush=4', f'--flush-mode={mode}', f'--csv={output}'],
                           check=True, stdout=subprocess.DEVNULL)
        subprocess.run(base + [f'--csv={output}'], check=True, stdout=subprocess.DEVNULL)
        with output.open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 6
        assert [r['flush_mode'] for r in rows] == ['write', 'write', 'read', 'read', 'none', 'none']
        for m in ('1', '8'):
            selected = [r for r in rows if r['M'] == m]
            assert len({r['rel_l2_vs_fp32'] for r in selected}) == 1, 'flush changed FFN output'
            assert len({r['max_abs_vs_fp32'] for r in selected}) == 1
        assert all(float(r['median_ms']) > 0 for r in rows)
        if platform.system() == 'Linux':
            for place in ('mapped', 'local'):
                local = pathlib.Path(tmp) / f'{place}.csv'
                for mode in ('write', 'read'):
                    subprocess.run(base + ['--flush=4', f'--flush-place={place}', f'--flush-mode={mode}',
                                           f'--csv={local}'], check=True, stdout=subprocess.DEVNULL)
                with local.open(newline='') as f:
                    local_rows = list(csv.DictReader(f))
                assert len(local_rows) == 4 and all(r['flush_place'] == place for r in local_rows)
                for r in local_rows:
                    reference = next(old for old in rows if old['M'] == r['M'])
                    assert r['rel_l2_vs_fp32'] == reference['rel_l2_vs_fp32']
        else:
            for place in ('mapped', 'local'):
                result = subprocess.run(base + [f'--flush-place={place}'], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, universal_newlines=True)
                assert result.returncode == 2
        # Refuse mixed schemas without modifying the existing experiment file.
        old = pathlib.Path(tmp) / 'old.csv'
        old.write_text('label,weights,median_ms\nold,synthetic,1\n')
        before = old.read_bytes()
        result = subprocess.run(base + [f'--csv={old}'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        assert result.returncode != 0 and 'CSV schema differs' in result.stderr
        assert old.read_bytes() == before
        result = subprocess.run(base + ['--flush-mode=invalid'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        assert result.returncode == 2 and 'bad value' in result.stderr
    print('Benchmark CLI checks passed: flush modes, numerical invariance, CSV append/schema protection, invalid mode.')


if __name__ == '__main__':
    main()
