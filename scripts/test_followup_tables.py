#!/usr/bin/env python3
"""Check that follow-up tables reject missing/duplicate evidence and keep protocols separate."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from arm_selection_table import summarize as arm
from cold_followup_table import summarize as cold
from cold_protocol_compare import summarize as protocol


class FollowupTables(unittest.TestCase):
    def capture(self, fn, rows, repeats):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fn(rows, repeats)
        return out.getvalue()

    def arm_rows(self):
        return [dict(weights='test', M='1', threads='1', label=f'r{r}', kernel=k, median_ms=str(t))
                for r in (1, 2) for k, t in [('neon_dot', r), ('neon_i8mm', 2 * r)]]

    def test_paired_ratios(self):
        self.assertIn('ratios 2.000', self.capture(arm, self.arm_rows(), 2))

    def test_missing_pair(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.capture(arm, self.arm_rows()[:-1], 2)

    def test_missing_repeat(self):
        with self.assertRaisesRegex(ValueError, 'expected 3 pairs'):
            self.capture(arm, self.arm_rows(), 3)

    def test_duplicate(self):
        rows = self.arm_rows()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.capture(arm, rows + rows[:1], 2)

    def cold_rows(self):
        return [dict(weights='test', M='1', variant='opt_int8', threads='4', warmup='3',
                     label=f'block_r{r}', flush_mode=mode, median_ms=str(t), t_gemm1='0.2',
                     t_gemm2='0.1', t_quant_x='0.01', t_quant_h='0.02')
                for r in (1, 2) for mode, t in [('read', 1), ('write', 2)]]

    def test_flush_protocols_kept_separate(self):
        self.assertIn('T=4 warmup=3 block flush_place=main: 2.000', self.capture(cold, self.cold_rows(), 2))

    def test_flush_placement_kept_separate(self):
        rows = self.cold_rows()
        local = [{**r, 'flush_place': 'local', 'median_ms': '0.5'} for r in rows]
        output = self.capture(cold, rows + local, 2)
        self.assertIn('flush_place=main: 2.000', output)
        self.assertIn('flush_place=local: 1.000', output)

    def test_cold_missing_repeat(self):
        with self.assertRaisesRegex(ValueError, 'expected 2 processes'):
            self.capture(cold, self.cold_rows()[:-1], 2)

    def protocol_rows(self):
        # Two repeats, two protocols; FP32 has two configurations (the faster one must win), INT8 one.
        base = dict(weights='w', M='1', threads='16', flush_mb='256', wq='per_channel', aq='asym',
                    agran='per_token', tile='0')
        rows = []
        for r in (1, 2):
            for mode, place, f_fast, f_slow, i8 in [('write', 'main', 4.0, 9.0, 1.0), ('read', 'local', 2.0, 9.0, 1.0)]:
                proto = dict(flush_mode=mode, flush_place=place)
                rows.append({**base, **proto, 'label': f'fp32_il_r{r}', 'variant': 'parallel_fp32',
                             'decomp': 'tiles', 'median_ms': str(f_fast * r)})
                rows.append({**base, **proto, 'label': f'fp32_il_r{r}', 'variant': 'openblas',
                             'decomp': 'auto', 'median_ms': str(f_slow)})
                rows.append({**base, **proto, 'label': f'int8_block_r{r}', 'variant': 'opt_int8',
                             'decomp': 'tiles', 'median_ms': str(i8 * r)})
        return rows

    def test_protocols_not_pooled(self):
        output = self.capture(protocol, self.protocol_rows(), 2)
        self.assertIn('== w, write:main', output)
        self.assertIn('== w, read:local', output)
        # write:main: FP32 median(4, 8) = 6, INT8 median(1, 2) = 1.5 -> 4.00; read:local: 3 / 1.5 -> 2.00
        self.assertRegex(output, r'\n   1\s+4\.00\s+2\.00\n')
        self.assertIn('parallel_fp32 tiles il t16 | opt_int8 tiles block t16', output)

    def test_protocol_missing_repeat(self):
        with self.assertRaisesRegex(ValueError, 'expected 2 processes'):
            self.capture(protocol, self.protocol_rows()[:-1], 2)

    def test_protocol_duplicate(self):
        rows = self.protocol_rows()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.capture(protocol, rows + rows[:1], 2)

    def test_protocol_rejects_other_recipe_and_warm_rows(self):
        rows = self.protocol_rows()
        with self.assertRaisesRegex(ValueError, 'accurate recipe'):
            self.capture(protocol, rows[:2] + [{**rows[2], 'aq': 'sym'}] + rows[3:], 2)
        with self.assertRaisesRegex(ValueError, 'cold rows'):
            self.capture(protocol, [{**rows[0], 'flush_mb': '0'}] + rows[1:], 2)

    def test_protocol_requires_both_sides(self):
        rows = [r for r in self.protocol_rows() if not r['label'].startswith('int8')]
        with self.assertRaisesRegex(ValueError, 'both FP32 and INT8'):
            self.capture(protocol, rows, 2)

    def test_failed_command_recorded_with_errexit(self):
        with tempfile.TemporaryDirectory(prefix='ffn-record-test-') as tmp:
            path = Path(tmp)
            (path / 'logs').mkdir()
            result = subprocess.run(
                ['bash', '-c', 'set -e; source "$1"; record expected_failure sh -c "exit 7"',
                 'test', str(Path(__file__).with_name('lib_record.sh').resolve())],
                env={**os.environ, 'STEP_DIR': tmp}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            self.assertEqual(result.returncode, 7)
            self.assertIn('-> exit 7', (path / 'commands.txt').read_text())


if __name__ == '__main__':
    unittest.main()
