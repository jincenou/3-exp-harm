"""Synthetic contract checks for analysis; no synthetic scores enter reports."""
import csv
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from analyze import (audit_method, derived_select, metric_summary, paired_bootstrap,
                     paired_rows, run_hash, verify_live_selection, LIVE_DERIVED_ATOL)
import analyze


def example_rows():
    return [dict(pair_id=f'p{i}', scene=f's{i // 2}', log=f'l{i // 2}',
                 camera='CAM_FRONT', exposure_key=f'x{i}', edited=True,
                 source_version='synthetic_fixture_only', condition_label='unknown') for i in range(4)]


def example_record(row, digest):
    return dict(row, run_identity_sha256=digest, group=None, dit_calls=1,
                lpips=0.4, psnr=20.0, ssim=0.8,
                input_lpips=0.5, input_psnr=18.0, input_ssim=0.7,
                asset_lpips=0.3, asset_psnr=19.0, asset_ssim=0.75,
                roi=[10, 20, 74, 84], asset_visible=True,
                seconds=0.1, peak_gpu_bytes=1024, selected_expert=None)


class AnalysisContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dh_scene_analysis_')
        self.path = Path(self.temporary.name)
        self.rows = example_rows()
        for shard in (0, 1):
            directory = self.path / f'shard_{shard:02d}'
            (directory / 'records').mkdir(parents=True)
            identity = dict(label='unit', split='val', limit=0,
                manifest_sha256='manifest', config_sha256='config', checkpoint_sha256='checkpoint',
                bank_sha256=None, router_sha256=None, assignments_sha256=None,
                mode='single', expert=0, shard=shard, shards=2,
                evaluator_sha256='unit-test-evaluator')
            (directory / 'identity.json').write_text(json.dumps(identity))
            (directory / 'status.json').write_text(json.dumps(dict(status='complete', done=2, total=2, max_dit_calls=1)))
            for row in self.rows[shard::2]:
                record = example_record(row, run_hash(identity))
                (directory / 'records' / (row['pair_id'] + '.json')).write_text(json.dumps(record))

    def tearDown(self):
        self.temporary.cleanup()

    def audit(self):
        return audit_method(self.path, 'unit', 'val', self.rows, 'manifest', {}, None)

    def change_record(self, mutate):
        path = self.path / 'shard_00/records/p0.json'
        record = json.loads(path.read_text())
        mutate(record)
        path.write_text(json.dumps(record))

    def test_complete_exact_shards_pass(self):
        records, receipt = self.audit()
        self.assertEqual([r['pair_id'] for r in records], ['p0', 'p1', 'p2', 'p3'])
        self.assertEqual(receipt['pairs'], 4)

    def test_missing_record_rejected_despite_complete_status(self):
        (self.path / 'shard_00/records/p0.json').unlink()
        with self.assertRaisesRegex(ValueError, 'ID coverage'):
            self.audit()

    def test_extra_record_rejected(self):
        path = self.path / 'shard_00/records/extra.json'
        path.write_text((self.path / 'shard_00/records/p0.json').read_text())
        with self.assertRaisesRegex(ValueError, 'ID coverage'):
            self.audit()

    def test_wrong_record_provenance_rejected(self):
        self.change_record(lambda r: r.update(run_identity_sha256='different'))
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.audit()

    def test_wrong_scene_rejected(self):
        self.change_record(lambda r: r.update(scene='another_scene'))
        with self.assertRaisesRegex(ValueError, 'metadata'):
            self.audit()

    def test_nonfinite_score_rejected(self):
        self.change_record(lambda r: r.update(lpips=float('nan')))
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            self.audit()

    def test_empty_roi_cannot_have_zero_or_other_score(self):
        self.change_record(lambda r: r.update(roi=None, asset_visible=False, asset_lpips=0.0))
        with self.assertRaisesRegex(ValueError, 'Empty asset ROI'):
            self.audit()

    def test_two_denoising_calls_rejected(self):
        self.change_record(lambda r: r.update(dit_calls=2))
        with self.assertRaisesRegex(ValueError, 'one-step'):
            self.audit()

    def test_mixed_method_shards_rejected(self):
        directory = self.path / 'shard_01'
        identity = json.loads((directory / 'identity.json').read_text())
        identity['checkpoint_sha256'] = 'other_weights'
        (directory / 'identity.json').write_text(json.dumps(identity))
        for path in (directory / 'records').glob('*.json'):
            record = json.loads(path.read_text())
            record['run_identity_sha256'] = run_hash(identity)
            path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'mixes different'):
            self.audit()

    def test_exposure_and_scene_equal_weights(self):
        rows = [dict(pair_id='a', exposure_key='x', scene='s0', log='l0', lpips=10.0),
                dict(pair_id='b', exposure_key='x', scene='s0', log='l0', lpips=30.0),
                dict(pair_id='c', exposure_key='y', scene='s0', log='l0', lpips=20.0),
                dict(pair_id='d', exposure_key='z', scene='s1', log='l1', lpips=100.0)]
        summary = metric_summary(rows, 'lpips')
        self.assertEqual(summary['pairs'], 4)
        self.assertEqual(summary['exposures'], 3)
        self.assertEqual(summary['pair_mean'], 40.0)
        self.assertEqual(summary['scene_equal'], 60.0)

    def test_bootstrap_uses_two_logs_not_four_pairs(self):
        rows = [dict(row, lpips=-0.1) for row in self.rows]
        result = paired_bootstrap(rows, 'lpips', repeats=500)
        self.assertEqual(result['logs'], 2)
        self.assertAlmostEqual(result['scene_equal_ci95'][0], -0.1)
        self.assertAlmostEqual(result['scene_equal_ci95'][1], -0.1)

    def test_pairing_rejects_different_roi_support(self):
        records, _ = self.audit()
        changed = [dict(r) for r in records]
        changed[0]['roi'] = [20, 20, 84, 84]
        with self.assertRaisesRegex(ValueError, 'different asset ROI'):
            paired_rows(changed, records)

    def test_derived_choices_have_no_fake_runtime(self):
        a, _ = self.audit()
        b = [dict(r, lpips=0.2) for r in a]
        groups = {r['pair_id']: i % 2 for i, r in enumerate(a)}
        result = derived_select({'E0': a, 'E1': b}, groups, 'permuted')
        self.assertEqual([r['selected_expert'] for r in result], [1, 0, 1, 0])
        self.assertEqual([r['lpips'] for r in result], [0.2, 0.4, 0.2, 0.4])
        self.assertTrue(all(r['seconds'] is None and r['dit_calls'] is None for r in result))

    def cli_fixture(self):
        root = self.path / 'synthetic_project'
        (root / 'data').mkdir(parents=True)
        (root / 'code').mkdir()
        (root / 'audit').mkdir()
        (root / 'configs').mkdir()
        manifest = root / 'data/val.jsonl'
        manifest.write_text(''.join(json.dumps(r) + '\n' for r in self.rows))
        assignments = root / 'data/val_assignments.jsonl'
        groups = [dict(pair_id=r['pair_id'], group=i % 2, scene=r['scene'], log=r['log']) for i, r in enumerate(self.rows)]
        assignments.write_text(''.join(json.dumps(r) + '\n' for r in groups))
        config = root / 'configs/base.json'
        config.write_text('{}')
        names = ('evaluate.py', 'model.py', 'adapters.py', 'routing.py', 'features.py', 'pix2pix_turbo_harmonizer.py')
        for name in names:
            (root / 'code' / name).write_text('# Synthetic audit fixture only\n')
        (root / 'audit/data_receipt.json').write_text(json.dumps({'status': 'passed',
            'manifests': {'val': {'sha256': analyze.sha(manifest)}}}))
        labels = ('G_continue', 'E0', 'E1', 'mean', 'routed', 'permuted')
        for label in labels:
            mode = label if label in ('mean', 'routed', 'permuted') else 'single'
            for shard in (0, 1):
                directory = root / f'runs/evaluation/val/{label}/shard_{shard:02d}'
                (directory / 'records').mkdir(parents=True)
                identity = dict(label=label, split='val', limit=0, shard=shard, shards=2,
                    manifest_sha256=analyze.sha(manifest), config_sha256=analyze.sha(config),
                    checkpoint_sha256=label if mode == 'single' else None,
                    bank_sha256=['E0', 'E1'] if mode != 'single' else None, router_sha256=None,
                    assignments_sha256=analyze.sha(assignments), mode=mode, expert=0,
                    evaluator_sha256=analyze.sha(root / 'code/evaluate.py'),
                    implementation_sha256={name: analyze.sha(root / 'code' / name) for name in names[1:]})
                (directory / 'identity.json').write_text(json.dumps(identity))
                (directory / 'status.json').write_text(json.dumps(dict(status='complete', done=2, total=2, max_dit_calls=1)))
                for index in range(shard, 4, 2):
                    row = example_record(self.rows[index], run_hash(identity))
                    row['group'] = index % 2
                    if label in ('E0', 'E1'):
                        row['lpips'] = 0.2 if row['group'] == int(label[-1]) else 0.5
                    elif label == 'mean':
                        row['lpips'] = 0.3
                    elif label in ('routed', 'permuted'):
                        row['selected_expert'] = row['group'] if label == 'routed' else 1 - row['group']
                        row['lpips'] = 0.2 if label == 'routed' else 0.5
                    (directory / 'records' / (row['pair_id'] + '.json')).write_text(json.dumps(row))
        out = root / 'reports/integration'
        arguments = ['analyze.py', '--split', 'val', '--manifest', str(manifest), '--config', str(config),
                     '--labels', *labels, '--expert-labels', 'E0', 'E1',
                     '--assignments', str(assignments), '--out', str(out), '--bootstrap', '100']
        return root, out, arguments

    def test_complete_cli_produces_matrix_and_validation_selection(self):
        root, out, arguments = self.cli_fixture()
        with patch.object(analyze, 'ROOT', root), patch('sys.argv', arguments), patch('builtins.print'):
            analyze.main()
        summary = json.loads((out / 'summary.json').read_text())
        self.assertAlmostEqual(summary['summary']['derived_centroid']['metrics']['lpips']['scene_equal'], 0.2)
        self.assertEqual(summary['fixed_best_expert']['best_expert'], 'E0')
        self.assertIsNone(summary['summary']['derived_centroid']['timing']['median_seconds'])
        self.assertTrue((out / 'expert_group_matrix.csv').is_file())
        self.assertEqual(summary['measured_methods'], ['G_continue', 'E0', 'E1', 'mean', 'routed', 'permuted'])
        self.assertEqual(summary['live_vs_derived_max_metric_difference']['routed']['lpips'], 0)
        with (out / 'routing_pairwise_summary.csv').open(encoding='utf-8-sig') as stream:
            comparisons = list(csv.DictReader(stream))
        lpips = {row['reference']: row for row in comparisons if row['metric'] == 'lpips'}
        self.assertEqual(set(lpips), {'derived_fixed_best', 'mean', 'permuted'})
        self.assertAlmostEqual(float(lpips['mean']['scene_equal']), -0.1)
        self.assertEqual(int(lpips['mean']['bootstrap_logs']), 2)
        self.assertAlmostEqual(json.loads(lpips['permuted']['scene_equal_ci95'])[1], -0.3)
        with (out / 'routing_pairwise_strata.csv').open(encoding='utf-8-sig') as stream:
            strata = list(csv.DictReader(stream))
        group = next(row for row in strata if row['reference'] == 'derived_fixed_best' and
                     row['stratum'] == 'group' and row['value'] == '1' and row['metric'] == 'lpips')
        self.assertAlmostEqual(float(group['scene_equal']), -0.3)
        self.assertEqual(int(group['bootstrap_logs']), 2)
        self.assertTrue(all(row['scene_equal_ci95'] == 'null' for row in strata if row['stratum'] == 'log'))

    def test_cli_mismatched_live_selection_fails_before_passed_report(self):
        root, out, arguments = self.cli_fixture()
        path = root / 'runs/evaluation/val/routed/shard_00/records/p0.json'
        record = json.loads(path.read_text())
        record['lpips'] += 0.01
        path.write_text(json.dumps(record))
        with patch.object(analyze, 'ROOT', root), patch('sys.argv', arguments), patch('builtins.print'):
            with self.assertRaisesRegex(ValueError, 'fixed numeric tolerance'):
                analyze.main()
        receipt = json.loads((out / 'live_consistency.json').read_text())
        self.assertEqual(receipt['status'], 'failed')
        self.assertEqual(receipt['violations'][0]['pair_id'], 'p0')
        self.assertEqual(receipt['absolute_tolerance'], LIVE_DERIVED_ATOL)
        self.assertEqual(json.loads((out / 'summary.json').read_text())['status'], 'failed')
        self.assertEqual(json.loads((out / 'audit.json').read_text())['status'], 'failed')
        self.assertFalse((out / 'aggregate.csv').exists())

    def test_numeric_tolerances_are_metric_specific_and_not_averaged(self):
        records, _ = self.audit()
        live = [dict(row) for row in records]
        live[0]['lpips'] += 0.5e-5
        live[1]['psnr'] += 0.5e-4
        live[2]['asset_ssim'] -= 0.5e-5
        methods = {'routed': live, 'derived_centroid': records}
        audits = {'routed': {'identity': {'mode': 'routed'}}}
        verify_live_selection(methods, audits, self.path / 'numeric_pass')
        # Opposing errors must not cancel in a dataset mean.
        live[0]['lpips'] += 2e-5
        live[1]['lpips'] -= 2e-5
        with self.assertRaisesRegex(ValueError, 'fixed numeric tolerance'):
            verify_live_selection(methods, audits, self.path / 'numeric_fail')

    def test_consistency_failure_invalidates_and_preserves_previous_report(self):
        root, out, arguments = self.cli_fixture()
        with patch.object(analyze, 'ROOT', root), patch('sys.argv', arguments), patch('builtins.print'):
            analyze.main()
        path = root / 'runs/evaluation/val/permuted/shard_00/records/p0.json'
        record = json.loads(path.read_text())
        record['asset_psnr'] += 0.01
        path.write_text(json.dumps(record))
        with patch.object(analyze, 'ROOT', root), patch('sys.argv', arguments), patch('builtins.print'):
            with self.assertRaisesRegex(ValueError, 'fixed numeric tolerance'):
                analyze.main()
        self.assertEqual(json.loads((out / 'summary.json').read_text())['status'], 'failed')
        previous = json.loads((out / 'summary.json.before_consistency_failure').read_text())
        self.assertEqual(previous['status'], 'passed')


if __name__ == '__main__':
    unittest.main(verbosity=2)
