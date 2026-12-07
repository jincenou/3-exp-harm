"""CPU-only synthetic supervisor checks; no formal images or GPU jobs."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import postprocess as p


class PostprocessContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic_postprocess_', dir=p.ROOT / 'audit')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.code = self.root / 'code/distribution.py'
        self.code.parent.mkdir(parents=True)
        for name in ('distribution.py', 'postprocess.py', 'jobs.py'):
            (self.code.parent / name).write_text('synthetic fixture only\n')
        (self.root / 'run.sh').write_text('synthetic fixture only\n')
        self.protocol_path = self.root / 'configs/distribution.json'
        p.save_json(self.protocol_path, {'synthetic_fixture_only': True})
        weights = self.root / 'inception.pt'
        weights.write_bytes(b'synthetic weights')
        self.family = dict(distribution_protocol_path=str(self.protocol_path),
            distribution_protocol_sha256=p.sha(self.protocol_path), test_manifest_sha256='synthetic_manifest')
        self.family_path = self.root / 'runs/formal_test/family.json'
        p.save_json(self.family_path, self.family)
        self.protocol = {'weights_path': str(weights), 'weights_sha256': p.sha(weights)}
        self.environment = {'python': 'synthetic', 'packages': {}, 'library_sha256': {}}
        self.parity = dict(status='passed', subsets=100, tolerance=1e-10, errors={'mean': 0.0, 'std': 0.0})
        self.math_path = self.root / 'audit/distribution_engineering/math.json'
        self.image_path = self.root / 'audit/distribution_engineering/inception.json'
        p.save_json(self.math_path, dict(status='passed', code_sha256=p.sha(self.code),
            protocol_sha256=p.sha(self.protocol_path), environment=self.environment,
            no_test_pixels=True, no_gpu_used=True, analytic_fid_expected=6, analytic_fid_actual=6.0,
            independent_kid_expected=-.1, independent_kid_actual=-.1, kid_parity=self.parity))
        p.save_json(self.image_path, dict(status='passed', validation_only=True, test_pixels_accessed=False,
            samples=8, feature_shape=[8, 2048], official_extractor_max_absolute_error=0.0,
            aggregate_status='passed', distribution_sha256=p.sha(self.code),
            protocol_sha256=p.sha(self.protocol_path), environment=self.environment,
            actual_feature_kid_official_parity=self.parity))
        self.ready_path = self.root / 'audit/distribution_ready.json'
        self.ready = dict(status='passed', code_sha256=p.sha(self.code), protocol_sha256=p.sha(self.protocol_path),
            weights_sha256=p.sha(weights), environment=self.environment)
        self.bind_evidence()
        self.audit_path = self.root / 'audit/core.json'
        p.save_json(self.audit_path, {'synthetic_fixture_only': True})
        self.probe_path = self.root / 'runs/formal_test/runtime.json'
        p.save_json(self.probe_path, dict(status='passed', no_test_pixels=True, no_gpu_context=True,
            environment=self.environment, code_sha256=p.sha(self.code)))

    def bind_evidence(self):
        self.ready['evidence'] = {key: {'path': str(path), 'sha256': p.sha(path)} for key, path in
            [('math', self.math_path), ('inception', self.image_path)]}
        p.save_json(self.ready_path, self.ready)

    def freeze(self):
        return p.freeze_metric_implementation(self.root, self.family_path, self.family, self.protocol,
            self.audit_path, self.ready_path, self.ready, self.probe_path)

    def test_engineering_accepts_real_contract_shape_without_reading_images(self):
        path, ready = p.verify_engineering(self.root, self.family, self.protocol)
        self.assertEqual(path, self.ready_path)
        self.assertEqual(ready['environment'], self.environment)

    def test_unfinished_engineering_blocks_feature_launch(self):
        self.ready['status'] = 'running'
        self.bind_evidence()
        with self.assertRaisesRegex(ValueError, 'not all passed'):
            p.verify_engineering(self.root, self.family, self.protocol)

    def test_official_feature_difference_rejected(self):
        receipt = p.read(self.image_path)
        receipt['official_extractor_max_absolute_error'] = .001
        p.save_json(self.image_path, receipt)
        self.bind_evidence()
        with self.assertRaisesRegex(ValueError, 'engineering equivalence'):
            p.verify_engineering(self.root, self.family, self.protocol)

    def test_math_mismatch_rejected_even_when_status_claims_passed(self):
        receipt = p.read(self.math_path)
        receipt['analytic_fid_actual'] = 5.0
        p.save_json(self.math_path, receipt)
        self.bind_evidence()
        with self.assertRaisesRegex(ValueError, 'Gaussian FID'):
            p.verify_engineering(self.root, self.family, self.protocol)

    def test_stale_evidence_digest_rejected(self):
        self.math_path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'evidence was changed'):
            p.verify_engineering(self.root, self.family, self.protocol)

    def test_changed_runtime_blocks_lock(self):
        probe = p.read(self.probe_path)
        probe['environment'] = {'python': 'other'}
        p.save_json(self.probe_path, probe)
        with self.assertRaisesRegex(ValueError, 'current metric runtime'):
            self.freeze()
        self.assertFalse((self.family_path.parent / 'distribution_lock.json').exists())

    def test_metric_lock_is_idempotent_and_code_change_cannot_replace_it(self):
        path, lock = self.freeze()
        self.assertEqual(self.freeze(), (path, lock))
        (self.root / 'code/postprocess.py').write_text('changed supervisor')
        with self.assertRaisesRegex(ValueError, 'Frozen metric implementation'):
            self.freeze()
        self.assertEqual(p.read(path), lock)

    def test_async_36_jobs_use_eight_distinct_workers_and_only_distribution(self):
        active, jobs, verified = set(), [], []
        maximum = [0]
        async def run(name, arguments, devices):
            self.assertNotIn(devices[0], active)
            active.add(devices[0])
            maximum[0] = max(maximum[0], len(active))
            self.assertEqual(arguments[:2], ['code/distribution.py', 'extract'])
            self.assertNotIn('FVD', str(arguments))
            jobs.append(name)
            await asyncio.sleep(.002)
            active.remove(devices[0])
        def verify(root, label, shard, lock, count):
            self.assertEqual(count, len(range(shard, 10, 4)))
            verified.append((label, shard))
            return {'synthetic_fixture_only': True}
        with patch.object(p, 'execute', side_effect=run), patch.object(p, 'verify_cache_receipt', side_effect=verify):
            result = asyncio.run(p.extract_all(self.root, self.family_path, self.protocol_path,
                self.root / 'test.jsonl', list(range(8)), {}, 10))
        self.assertEqual(maximum[0], 8)
        self.assertEqual(len(set(jobs)), 36)
        self.assertEqual(set(verified), {(label, shard) for label in p.VARIANTS for shard in range(4)})
        self.assertEqual(len(result), 36)

    def test_failed_feature_worker_cancels_other_owned_jobs(self):
        cancelled = set()
        async def run(name, arguments, devices):
            try:
                if devices[0] == 0:
                    await asyncio.sleep(.001)
                    raise RuntimeError('synthetic failure')
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                cancelled.add(devices[0])
                raise
        with patch.object(p, 'execute', side_effect=run), patch.object(p, 'verify_cache_receipt') as verify:
            with self.assertRaises(ExceptionGroup):
                asyncio.run(p.extract_all(self.root, self.family_path, self.protocol_path,
                    self.root / 'test.jsonl', list(range(8)), {}, 10))
            verify.assert_not_called()
        self.assertEqual(cancelled, set(range(1, 8)))


if __name__ == '__main__':
    unittest.main()
