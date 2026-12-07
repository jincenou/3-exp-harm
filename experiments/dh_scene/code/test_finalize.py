"""CPU-only synthetic contracts; fixtures are temporary and never experiment evidence."""
import copy
import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import finalize as f


def dump(path, value):
    f.save_json(path, value)


def linefile(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(value) + '\n' for value in values))


class FinalizeContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic_finalize_', dir=f.ROOT / 'audit')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.val = self.root / 'reports/analysis/val/final'
        self.out = self.root / 'runs/formal_test'
        self.decision_path = self.root / 'reports/val_decision.json'
        self.evidence = f.Evidence()
        self.sha = self.evidence.sha
        for name in (*f.IMPLEMENTATION, 'evaluate.py', 'evaluate_test.py', 'fvd_metrics.py', 'analyze.py', 'assign.py', 'benchmark.py', 'jobs.py', 'finalize.py'):
            path = self.root / 'code' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('synthetic placeholder; never executable\n')
        (self.root / 'run.sh').write_text('synthetic placeholder\n')
        self.policy = {'confirmation': {'relative_lpips_threshold': .01}}
        dump(self.root / 'configs/decisions.json', self.policy)
        self.base = self.root / 'models/base.pt'
        self.base.parent.mkdir(parents=True)
        self.base.write_bytes(b'synthetic weight fixture')
        self.da = self.root / 'models/daclip_ViT-B-32.pt'
        self.da.write_bytes(b'synthetic controller fixture')
        dump(self.root / 'configs/base.json', {'checkpoint': str(self.base), 'checkpoint_sha256': self.sha(self.base),
            'history_frames': 0, 'diffusion_forward_calls': 1})
        self.config_sha = self.sha(self.root / 'configs/base.json')
        self.data = {}
        for split in ('train', 'val', 'test'):
            self.data[split] = [dict(id=f'{split}{i}', pair_id=f'{split}{i}', split=split,
                scene=f's{i // 2}', log=f'l{i // 2}', camera='CAM_FRONT', input='/does/not/exist.png') for i in range(8 if split == 'val' else 4)]
            linefile(self.root / f'data/{split}.jsonl', self.data[split])
        dump(self.root / 'audit/data_receipt.json', {'status': 'passed', 'synthetic_fixture_only': True,
            'manifests': {split: {'sha256': self.sha(self.root / f'data/{split}.jsonl')} for split in self.data}})
        self.router = self.root / 'features/router.json'
        arrays = self.router.with_suffix('.npz')
        arrays.parent.mkdir(parents=True)
        arrays.write_bytes(b'synthetic centroid arrays')
        dump(self.router, {'source_receipts': [{'weight_sha256': self.sha(self.da)}]})
        ready = dict(status='passed', k=2, backend='daclip', test_used_for_selection=False, evidence={})
        for name, path in (('router_metadata', self.router), ('router_npz', arrays)):
            ready[name + '_path'], ready[name + '_sha256'] = str(path), self.sha(path)
        for split in ('train', 'val'):
            path = self.root / f'features/{split}_assignments.jsonl'
            linefile(path, [dict(row, group=i % 2) for i, row in enumerate(self.data[split])])
            ready[split + '_assignments_path'], ready[split + '_assignments_sha256'] = str(path), self.sha(path)
        self.ready_path = self.root / 'audit/features_ready.json'
        dump(self.ready_path, ready)
        dump(self.root / 'audit/features_source.json', {'files': []})
        dump(self.root / 'configs/distribution.json', dict(image_export={'shape_hwc': [576, 1024, 3]},
            variants=[*f.LABELS, 'input', 'gt'], weights_path=str(self.da), weights_sha256=self.sha(self.da)))
        dump(self.root / 'configs/fvd.json', {'synthetic_fixture_only': True})
        clip_path = self.root / 'data/fvd_test.jsonl'
        linefile(clip_path, [{'synthetic_fixture_only': True}])
        dump(self.root / 'audit/fvd_ready.json', dict(status='passed',
            protocol_sha256=self.sha(self.root / 'configs/fvd.json'), weights_path=str(self.da), weights_sha256=self.sha(self.da),
            clip_manifest_path=str(clip_path), clip_manifest_sha256=self.sha(clip_path),
            implementation_sha256=self.sha(self.root / 'code/fvd_metrics.py')))
        dump(self.root / 'audit/distribution_engineering/core_equivalence.json', dict(status='passed',
            old_evaluator_sha256=self.sha(self.root / 'code/evaluate.py'), new_evaluator_sha256=self.sha(self.root / 'code/evaluate_test.py'),
            image_protocol_sha256=self.sha(self.root / 'configs/distribution.json'), metric_max_abs_difference=0.0,
            all_prediction_png_equal=True, all_image_hashes_verified=True, test_pixels_accessed=False,
            samples=8, comparisons=16, checks=[dict(pair_id=row['pair_id'], mode=mode,
                metric_max_abs_difference=0.0, prediction_png_equal=True, dit_calls=1)
                for row in self.data['val'] for mode in ('U', 'routed')]))
        self.ready = ready
        for name in ('G', 'G_continue', 'E0', 'E1'):
            weight = self.root / 'runs' / name / 'final.pt'
            weight.parent.mkdir(parents=True)
            weight.write_bytes(('synthetic adapter ' + name).encode())
        self.common_sha = self.sha(self.root / 'runs/G/final.pt')
        ledger = [dict(global_position=i, pair_id=f'train{i}', weight=1.0, epoch=0) for i in range(4)]
        self.ledgers = {'G': ('ledger_common', ledger), 'G_continue': ('ledger_uniform_02', ledger),
                        'E0': ('ledger_bank_0_02', ledger[::2]), 'E1': ('ledger_bank_1_02', ledger[1::2])}
        for name, (filename, records) in self.ledgers.items():
            path = self.root / 'data' / (filename + '.jsonl')
            linefile(path, records)
            dump(self.root / 'audit' / f'train_{name}.json', dict(status='passed', engineering_only=False,
                logical_ledger_exact=True, optimizer_complete=True, validation_coverage_verified=True,
                frozen_sha256='synthetic_shared_backbone', samples=len(records),
                final_checkpoint_sha256=self.sha(self.root / 'runs' / name / 'final.pt'),
                identity=dict(config_sha256=self.config_sha, manifest_sha256=self.sha(self.root / 'data/train.jsonl'),
                validation_manifest_sha256=self.sha(self.root / 'data/val.jsonl'), ledger_sha256=self.sha(path),
                init_sha256=self.common_sha)))
        dump(self.root / 'runs/specialization_plan.json', dict(target_passes=2, identity=dict(
            config_sha256=self.config_sha, policy_sha256=self.sha(self.root / 'configs/decisions.json'),
            common_sha256=self.common_sha, features_ready_sha256=self.sha(self.ready_path),
            train_assignments_sha256=ready['train_assignments_sha256'],
            val_assignments_sha256=ready['val_assignments_sha256'], k=2)))
        dump(self.root / 'audit/budget_02.json', {'extend_both': False, 'test_used': False})
        self.methods = {}
        for label in f.LABELS:
            directory = self.root / 'runs/evaluation/val' / label / 'shard_00'
            source = {}
            for row in self.data['val']:
                path = directory / 'records' / (row['pair_id'] + '.json')
                dump(path, row)
                source[str(path)] = self.sha(path)
            banked = label in ('mean', 'routed', 'permuted')
            identity = dict(label=label, split='val', limit=0, config_sha256=self.config_sha,
                checkpoint_sha256=self.sha(self.root / 'runs' / label / 'final.pt') if label in ('G_continue', 'E0', 'E1') else None,
                bank_sha256=[self.sha(self.root / 'runs' / name / 'final.pt') for name in f.EXPERTS] if banked else None,
                router_sha256=self.sha(self.router) if label in ('routed', 'permuted') else None,
                assignments_sha256=ready['val_assignments_sha256'], mode=label if banked else 'single', expert=0,
                evaluator_sha256=self.sha(self.root / 'code/evaluate.py'),
                implementation_sha256={name: self.sha(self.root / 'code' / name) for name in f.IMPLEMENTATION})
            self.methods[label] = dict(status='passed', pairs=len(self.data['val']), identity=identity, source_sha256=source)
        self.best = dict(best_expert='E0', scores={'E0': .41, 'E1': .42}, expert_order=list(f.EXPERTS),
            validation_manifest_sha256=self.sha(self.root / 'data/val.jsonl'),
            assignments_sha256=ready['val_assignments_sha256'],
            checkpoint_sha256={name: self.sha(self.root / 'runs' / name / 'final.pt') for name in f.EXPERTS})
        tolerance = {'lpips': 1e-5, 'psnr': 1e-4, 'ssim': 1e-5, 'asset_lpips': 1e-5, 'asset_psnr': 1e-4, 'asset_ssim': 1e-5}
        consistency = {'routed': {k: 0.0 for k in tolerance}, 'permuted': {k: 0.0 for k in tolerance}}
        self.summary = dict(status='passed', split='val', measured_methods=list(f.LABELS), fixed_best_expert=self.best,
            assignments_sha256=ready['val_assignments_sha256'], manifest_sha256=self.sha(self.root / 'data/val.jsonl'),
            analysis_code_sha256=self.sha(self.root / 'code/analyze.py'),
            data_receipt_sha256=self.sha(self.root / 'audit/data_receipt.json'),
            live_vs_derived_max_metric_difference=consistency, live_derived_absolute_tolerance=tolerance,
            summary={name: {'metrics': {'lpips': {'scene_equal': value}}} for name, value in
                [('B0', .5), ('G_continue', .4), ('E0', .41), ('E1', .42), ('mean', .415), ('routed', .41), ('permuted', .42)]})
        dump(self.val / 'summary.json', self.summary)
        dump(self.val / 'best_expert.json', self.best)
        dump(self.val / 'audit.json', dict(status='passed', methods=self.methods,
            manifest_sha256=self.sha(self.root / 'data/val.jsonl'), analysis_sha256=self.sha(self.root / 'code/analyze.py'),
            source_data_receipt_sha256=self.sha(self.root / 'audit/data_receipt.json')))
        dump(self.val / 'live_consistency.json', dict(status='passed', violations=[],
            absolute_tolerance=tolerance, max_metric_difference=consistency))
        for name in f.VAL_ARTIFACTS:
            if not (self.val / name).exists():
                (self.val / name).write_text('synthetic_fixture_only\n')
        self.decision = dict(status='decided', method_family='core7', methods=list(f.LABELS),
            test_used_for_selection=False, conclusion='Synthetic fixture only; not an experiment result.',
            confirmation_required=False, confirmation_completed=False, positive_claim=False)
        self.refresh_decision()

    def refresh_decision(self):
        self.decision['sources_sha256'] = {str(self.val / name): self.sha(self.val / name) for name in f.VAL_ARTIFACTS}
        path = self.root / 'configs/decisions.json'
        self.decision['sources_sha256'][str(path)] = self.sha(path)
        dump(self.decision_path, self.decision)

    def prepare(self):
        return f.prepare(self.root, self.val, self.decision_path, self.out, 4)

    def test_prepare_never_reads_pixels_and_resumes_identically(self):
        plan, _, _ = self.prepare()
        self.assertEqual(plan['best_expert'], 'E0')
        self.assertFalse((self.out / 'test_assignments.jsonl').exists())
        self.assertTrue(f.read_json(self.out / 'test_gate.json')['method_family_locked'])
        self.assertEqual(plan, self.prepare()[0])

    def test_stale_decision_refused(self):
        (self.val / 'paired_summary.csv').write_text('changed\n')
        with self.assertRaisesRegex(ValueError, 'not bound'):
            self.prepare()
        self.assertFalse((self.out / 'test_gate.json').exists())

    def test_pending_confirmation_refused(self):
        self.decision['confirmation_required'] = True
        self.refresh_decision()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.prepare()

    def test_completed_confirmation_requires_expanded_family(self):
        self.decision.update(confirmation_required=True, confirmation_completed=True)
        self.refresh_decision()
        with self.assertRaisesRegex(ValueError, 'expanded'):
            self.prepare()

    def test_large_gain_cannot_skip_controls_without_negative_mechanism_conclusion(self):
        positive = copy.deepcopy(self.summary)
        positive['summary']['routed']['metrics']['lpips']['scene_equal'] = .38
        with self.assertRaisesRegex(ValueError, 'At least 1%'):
            f.validate_decision(self.decision, self.decision['sources_sha256'], positive, self.policy)
        self.decision['nonconfirmation_reason'] = 'Synthetic example: held-out logs disagree; no supported positive claim.'
        self.assertAlmostEqual(f.validate_decision(self.decision, self.decision['sources_sha256'], positive, self.policy), .05)

    def test_wrong_fixed_best_refused(self):
        best = dict(self.best, best_expert='E1')
        dump(self.val / 'best_expert.json', best)
        self.refresh_decision()
        with self.assertRaisesRegex(ValueError, 'validation scene-equal'):
            self.prepare()

    def test_changed_weights_refused(self):
        (self.root / 'runs/E0/final.pt').write_bytes(b'changed weight')
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            self.prepare()

    def test_new_test_evaluator_change_invalidates_real_equivalence_gate(self):
        (self.root / 'code/evaluate_test.py').write_text('changed new evaluator\n')
        with self.assertRaisesRegex(ValueError, 'equivalence evidence'):
            self.prepare()

    def test_equivalence_cannot_use_test_witnesses(self):
        path = self.root / 'audit/distribution_engineering/core_equivalence.json'
        receipt = f.read_json(path)
        receipt['checks'][0]['pair_id'] = 'test0'
        dump(path, receipt)
        with self.assertRaisesRegex(ValueError, 'validation-only'):
            self.prepare()

    def test_export_protocol_change_invalidates_equivalence(self):
        path = self.root / 'configs/distribution.json'
        receipt = f.read_json(path)
        receipt['modified'] = True
        dump(path, receipt)
        with self.assertRaisesRegex(ValueError, 'equivalence evidence'):
            self.prepare()

    def test_low_disk_refused_without_deleting_anything(self):
        plan, _, _ = self.prepare()
        with patch.object(f.shutil, 'disk_usage', return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(RuntimeError, 'Insufficient disk'):
                f.image_space(self.root, plan)

    def test_incomplete_validation_refused(self):
        audit = f.read_json(self.val / 'audit.json')
        audit['methods'].pop('permuted')
        dump(self.val / 'audit.json', audit)
        self.refresh_decision()
        with self.assertRaisesRegex(ValueError, 'all seven'):
            self.prepare()

    def test_changed_record_refused(self):
        path = next(iter(self.methods['E0']['source_sha256']))
        dump(path, {'pair_id': 'bad'})
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            self.prepare()

    def test_live_numeric_failure_refused(self):
        receipt = f.read_json(self.val / 'live_consistency.json')
        receipt['status'] = 'failed'
        dump(self.val / 'live_consistency.json', receipt)
        self.refresh_decision()
        with self.assertRaisesRegex(ValueError, 'numeric tolerances'):
            self.prepare()

    def test_exact_ledger_partition_required(self):
        path = self.root / 'data/ledger_bank_0_02.jsonl'
        items = list(map(json.loads, path.read_text().splitlines()))
        items[0]['weight'] = 2.0
        linefile(path, items)
        audit = f.read_json(self.root / 'audit/train_E0.json')
        audit['identity']['ledger_sha256'] = self.sha(path)
        dump(self.root / 'audit/train_E0.json', audit)
        with self.assertRaisesRegex(ValueError, 'exact partition'):
            self.prepare()

    def make_assignments(self, plan, evidence):
        path = self.out / 'test_assignments.jsonl'
        linefile(path, [dict(row, group=i % 2) for i, row in enumerate(self.data['test'])])
        dump(path.with_suffix('.receipt.json'), dict(status='passed', operation='frozen_input_assignment_only',
            fit_performed=False, k_selection_performed=False, batch_size=1, rows=4,
            manifest_sha256=plan['test_manifest_sha256'], ready_sha256=self.sha(self.ready_path),
            router_metadata_sha256=plan['router_metadata_sha256'], router_npz_sha256=plan['router_npz_sha256'],
            output_sha256=self.sha(path), test_lock_sha256=self.sha(self.out / 'test_gate.json'),
            code_sha256=self.sha(self.root / 'code/assign.py'), routing_code_sha256=self.sha(self.root / 'code/routing.py'),
            features_code_sha256=self.sha(self.root / 'code/features.py'), weights_sha256=self.sha(self.da)))
        return path

    def test_assignment_and_family_contract(self):
        plan, audit, evidence = self.prepare()
        path = self.make_assignments(plan, evidence)
        self.assertEqual(path, f.validate_assignment(plan, self.out, evidence))
        family = f.read_json(f.freeze_family(plan, audit, self.out, path, evidence))
        self.assertEqual(set(family['methods']), set(f.LABELS))
        for label, identity in family['methods'].items():
            self.assertEqual(set(identity), set(f.TEST_METHOD_KEYS))
            self.assertEqual(identity['assignments_sha256'], self.sha(path))
            self.assertEqual(identity['evaluator_sha256'], plan['test_evaluator_sha256'])
            self.assertEqual(identity['image_protocol_sha256'], plan['image_protocol_sha256'])
        self.assertEqual(family['fixed_best_expert'], 'E0')

    def test_complete_shard_requires_all_shared_png_hashes(self):
        plan, audit, evidence = self.prepare()
        path = self.make_assignments(plan, evidence)
        family = f.read_json(f.freeze_family(plan, audit, self.out, path, evidence))
        directory = self.root / 'runs/evaluation/test/B0/shard_00'
        identity = dict(family['methods']['B0'], label='B0', split='test', limit=0, shard=0, shards=4,
            manifest_sha256=plan['test_manifest_sha256'], freeze_sha256=self.sha(self.out / 'family.json'))
        digest = hashlib.sha256(json.dumps({key: value for key, value in identity.items() if key != 'shard'},
            sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        dump(directory / 'identity.json', identity)
        dump(directory / 'status.json', dict(status='complete', done=1, total=1, max_dit_calls=1,
            all_images_exported=True, image_protocol_sha256=plan['image_protocol_sha256']))
        image_items = {}
        for kind, variant in (('prediction', 'B0'), ('input', 'input'), ('gt', 'gt')):
            image_path = self.root / 'visuals/test' / variant / 'test0.png'
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(b'synthetic png byte fixture')
            image_items[kind] = {'path': str(image_path), 'sha256': self.sha(image_path)}
        dump(directory / 'records/test0.json', dict(pair_id='test0', run_identity_sha256=digest,
            dit_calls=1, images=image_items))
        self.assertTrue(f.completed_shard(self.root, plan, family, self.out, 'B0', 0, evidence))
        Path(image_items['input']['path']).unlink()
        self.assertFalse(f.completed_shard(self.root, plan, family, self.out, 'B0', 0, evidence))
        Path(image_items['input']['path']).write_bytes(b'changed bytes')
        with self.assertRaisesRegex(ValueError, 'checksum changed'):
            f.completed_shard(self.root, plan, family, self.out, 'B0', 0, evidence)

    def test_assignment_missing_id_refused_even_with_matching_output_digest(self):
        plan, _, evidence = self.prepare()
        path = self.make_assignments(plan, evidence)
        linefile(path, [dict(row, group=0) for row in self.data['test'][:3]])
        receipt = f.read_json(path.with_suffix('.receipt.json'))
        receipt['output_sha256'] = self.sha(path)
        dump(path.with_suffix('.receipt.json'), receipt)
        with self.assertRaisesRegex(ValueError, 'incorrect row count'):
            f.validate_assignment(plan, self.out, evidence)

    def test_assignment_duplicate_ids_refused_before_dict_can_hide_them(self):
        plan, _, evidence = self.prepare()
        path = self.make_assignments(plan, evidence)
        original = [dict(row, group=0) for row in self.data['test']]
        for corrupted in (original + [original[0]], original[:3] + [original[0]]):
            with self.subTest(rows=len(corrupted)):
                linefile(path, corrupted)
                receipt = f.read_json(path.with_suffix('.receipt.json'))
                receipt['output_sha256'] = self.sha(path)
                dump(path.with_suffix('.receipt.json'), receipt)
                with self.assertRaisesRegex(ValueError, 'duplicate IDs'):
                    f.validate_assignment(plan, self.out, evidence)

    def test_command_contract_uses_live_permuted_and_frozen_test(self):
        plan, _, _ = self.prepare()
        command = f.evaluation_arguments(self.root, plan, self.out, 'permuted', 3)
        self.assertEqual(command[command.index('--mode') + 1], 'permuted')
        self.assertEqual(command[command.index('--split') + 1], 'test')
        self.assertEqual(command[command.index('--shards') + 1], '4')
        self.assertIn('--router', command)
        self.assertIn('--freeze', command)
        self.assertNotIn('--limit', command)

    def test_evaluation_async_uses_eight_workers_and_joins_all_28_shards(self):
        plan, audit, evidence = self.prepare()
        path = self.make_assignments(plan, evidence)
        f.freeze_family(plan, audit, self.out, path, evidence)
        completed, running = set(), set()
        maximum = [0]
        async def simulated_execute(name, arguments, gpus):
            self.assertEqual(len(gpus), 1)
            self.assertNotIn(gpus[0], running)
            running.add(gpus[0])
            maximum[0] = max(maximum[0], len(running))
            await asyncio.sleep(.002)
            completed.add((arguments[arguments.index('--label') + 1], int(arguments[arguments.index('--shard') + 1])))
            running.remove(gpus[0])
        def simulated_complete(root, plan, family, output, label, shard, evidence):
            return (label, shard) in completed
        args = SimpleNamespace(val_analysis=self.val, confirmation=self.decision_path, out=self.out,
            shards=4, stage='evaluate', gpus=list(range(8)), benchmark_gpu=0, wait_for_benchmark_gpu=False)
        with patch.object(f, 'ROOT', self.root), patch.object(f, 'execute', side_effect=simulated_execute), \
             patch.object(f, 'completed_shard', side_effect=simulated_complete):
            asyncio.run(f.orchestrate(args))
        self.assertEqual(maximum[0], 8)
        self.assertEqual(len(completed), 28)
        self.assertEqual(f.read_json(self.out / 'status.json')['status'], 'complete')
        with patch.object(f, 'ROOT', self.root), patch.object(f, 'execute', new_callable=AsyncMock) as executor, \
             patch.object(f, 'completed_shard', side_effect=simulated_complete):
            asyncio.run(f.orchestrate(args))
            executor.assert_not_awaited()

    def test_failed_gpu_worker_cancels_siblings_and_never_marks_stage_complete(self):
        plan, audit, evidence = self.prepare()
        path = self.make_assignments(plan, evidence)
        f.freeze_family(plan, audit, self.out, path, evidence)
        started, cancelled = set(), set()
        async def failing_execute(name, arguments, gpus):
            started.add(gpus[0])
            try:
                if gpus[0] == 0:
                    await asyncio.sleep(.001)
                    raise RuntimeError('synthetic worker failure')
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                cancelled.add(gpus[0])
                raise
        args = SimpleNamespace(val_analysis=self.val, confirmation=self.decision_path, out=self.out,
            shards=4, stage='evaluate', gpus=list(range(8)), benchmark_gpu=0, wait_for_benchmark_gpu=False)
        with patch.object(f, 'ROOT', self.root), patch.object(f, 'execute', side_effect=failing_execute), \
             patch.object(f, 'completed_shard', return_value=False):
            with self.assertRaises(ExceptionGroup):
                asyncio.run(f.orchestrate(args))
        self.assertEqual(started, set(range(8)))
        self.assertEqual(cancelled, set(range(1, 8)))
        self.assertEqual(f.read_json(self.out / 'status.json')['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
