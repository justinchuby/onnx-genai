import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('checkpoint_compare', Path(__file__).with_name('compare_checkpoint_logits.py'))
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


class ComparisonAcceptance(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='nxrt-comparator-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ref = self.root / 'ref'; self.ref.mkdir()
        self.prefix = self.root / 'native'
        self.stdout = self.root / 'stdout'
        raw = struct.pack('<6f', 0., 1., -2., 3., 0., -1.)
        (self.ref / 'logits.f32').write_bytes(raw)
        self.reference = {'outputs': {'shape': [2, 3], 'dtype': 'float32', 'raw_endian': 'little', 'logits_raw_sha256': hashlib.sha256(raw).hexdigest()}, 'steps': [{'consumed_ids': [1, 2], 'queried_logit_position': 1, 'argmax': 1}, {'consumed_ids': [2], 'queried_logit_position': 2, 'argmax': 0}]}
        self.native = {'scope': 'native_cpu_actual_checkpoint_forward', 'consumed_ids': [[1, 2], [2]], 'prompt_ids': [1, 2], 'teacher_forced_id': 2, 'provider': 'native_cpu', 'context_lengths': [2, 3], 'queried_logit_positions': [1, 2], 'dtype': 'little_endian_f32', 'logits_widths': [3, 3], 'greedy_ids': [1, 0]}
        self.row(0).write_bytes(raw[:12]); self.row(1).write_bytes(raw[12:])
        self.publish()

    def row(self, index):
        return Path(f'{self.prefix}.step{index}.f32')

    def publish(self):
        (self.ref / 'receipt.json').write_text(json.dumps(self.reference))
        self.stdout.write_text(json.dumps(self.native) + '\n')

    def run_comparison(self):
        self.publish()
        return compare.run(self.ref, self.prefix, self.stdout, 0.0002, 0.0002)

    def test_equal_complete_rows(self):
        self.assertTrue(self.run_comparison()['status'].startswith('passed'))

    def test_discrepancy_counts_actual_failed_value(self):
        self.row(0).write_bytes(struct.pack('<3f', 0.1, 1., -2.))
        result = self.run_comparison()
        self.assertTrue(result['status'].startswith('failed'))
        self.assertEqual(result['rows'][0]['failed_values'], 1)

    def test_nonfinite_and_truncated_rows_refused(self):
        for raw in [struct.pack('<3f', 0., float('nan'), -2.), b'\0' * 11]:
            with self.subTest(raw=raw):
                self.row(0).write_bytes(raw)
                with self.assertRaises(ValueError): self.run_comparison()

    def test_different_history_or_cache_position_refused(self):
        self.native['queried_logit_positions'] = [0, 2]
        with self.assertRaisesRegex(ValueError, 'histories/cache lengths/queried positions'): self.run_comparison()

    def test_declared_argmax_not_trusted(self):
        self.native['greedy_ids'] = [0, 0]
        with self.assertRaisesRegex(ValueError, 'greedy IDs'): self.run_comparison()

    def test_reference_bytes_bound_to_receipt(self):
        (self.ref / 'logits.f32').write_bytes(struct.pack('<6f', 0.1, 1., -2., 3., 0., -1.))
        with self.assertRaisesRegex(ValueError, 'independent reference receipt'): self.run_comparison()


if __name__ == '__main__':
    unittest.main(verbosity=2)
