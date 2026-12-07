"""CPU checks of timing design and parameter accounting; no invented timings."""
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from benchmark import gpu_processes, parameter_counts, rotated_order, select_inputs


class Count:
    def __init__(self, value):
        self.value = value

    def numel(self):
        return self.value


class BenchmarkContracts(unittest.TestCase):
    def test_inputs_cover_scenes_and_ignore_quality_scores(self):
        rows = [dict(pair_id=f'p{s}_{i}', scene=f's{s}', edited=bool(i % 2), timestamp_us=i,
                     lpips=float(100 - i)) for s in range(10) for i in range(8)]
        chosen = select_inputs(rows)
        self.assertEqual(len(chosen), 20)
        self.assertEqual(Counter(r['scene'] for r in chosen), {f's{s}': 2 for s in range(10)})
        self.assertEqual(Counter(r['edited'] for r in chosen), {True: 10, False: 10})
        changed = [dict(r, lpips=-r['lpips']) for r in reversed(rows)]
        self.assertEqual([r['pair_id'] for r in chosen], [r['pair_id'] for r in select_inputs(changed)])

    def test_complete_rotation_balances_each_method_position(self):
        labels = ['B0', 'G_continue', 'routed', 'mean']
        orders = [rotated_order(labels, i) for i in range(4)]
        for position in range(4):
            self.assertEqual({order[position] for order in orders}, set(labels))
        with self.assertRaises(ValueError):
            rotated_order(['same', 'same'], 0)

    def test_selection_cap_never_silently_drops_entire_scenes(self):
        rows = [dict(pair_id=str(i), scene=str(i), edited=True) for i in range(21)]
        with self.assertRaises(ValueError):
            select_inputs(rows, maximum=20)

    def test_rank8_bank_has_distinct_total_active_and_resident_counts(self):
        modules = {str(i): SimpleNamespace(a=Count(8 * 5120), b=Count(1280 * 8),
                    bank_a=Count(3 * 8 * 5120), bank_b=Count(3 * 1280 * 8)) for i in range(4)}
        model = SimpleNamespace(parameters=lambda: [Count(1000000)] +
                [parameter for module in modules.values() for parameter in (module.a, module.b)])
        routed = parameter_counts(model, modules, None, 'routed', 3)
        mixed = parameter_counts(model, modules, None, 'mean', 3)
        self.assertEqual(routed['frozen_harmonizer_vae_parameters'], 1000000)
        self.assertEqual(routed['active_lora_parameters'], 204800)
        self.assertEqual(routed['total_expert_lora_parameters'], 614400)
        self.assertEqual(routed['resident_lora_elements'], 819200)
        self.assertEqual(mixed['active_lora_parameters'], 614400)

    def test_original_model_has_no_adapter_parameters(self):
        model = SimpleNamespace(parameters=lambda: [Count(1000000)])
        counts = parameter_counts(model, {}, None, 'single', 0)
        self.assertEqual(counts['total_expert_lora_parameters'], 0)
        self.assertEqual(counts['active_lora_parameters'], 0)

    def test_gpu_exclusivity_uses_uuid_and_rejects_other_process(self):
        with patch('benchmark.subprocess.run', return_value=SimpleNamespace(stdout='GPU-ours, 101\nGPU-other, 999\n')):
            self.assertEqual(gpu_processes('GPU-ours'), [101])
        with patch('benchmark.subprocess.run', return_value=SimpleNamespace(stdout='GPU-ours, 101\nGPU-ours, 102\n')):
            with self.assertRaises(RuntimeError):
                gpu_processes('GPU-ours')
        with patch('benchmark.subprocess.run', return_value=SimpleNamespace(stdout='')):
            with self.assertRaises(RuntimeError):
                gpu_processes('GPU-ours')


if __name__ == '__main__':
    unittest.main(verbosity=2)
