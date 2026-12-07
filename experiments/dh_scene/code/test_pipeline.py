"""CPU contracts for process ownership, real ledgers, and budget recovery.

Quality numbers below are isolated arithmetic fixtures, never experiment outputs.
No GPU, model checkpoint loading, or production training process is involved.
"""
import asyncio
import collections
import hashlib
import importlib.util
import json
import math
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import jobs

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('scene_continue_test', PROJECT / 'code/continue.py')
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


CHILD = '''import argparse, signal, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--trial')
p.add_argument('--ready')
p.add_argument('--checkpoint')
p.add_argument('--ignore', action='store_true')
p.add_argument('--finish', action='store_true')
a=p.parse_args()
def stop(signum, frame):
    time.sleep(0.12)
    Path(a.checkpoint).write_text('SIGTERM checkpoint complete')
    raise SystemExit(0)
signal.signal(signal.SIGTERM, signal.SIG_IGN if a.ignore else stop)
Path(a.ready).write_text('ready')
if not a.finish:
    while True:
        time.sleep(0.1)
'''


class ProcessOwnership(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='pipeline-process-', dir=PROJECT / 'audit')
        self.root = Path(self.temp.name)
        self.script = self.root / 'train.py'
        self.script.write_text(CHILD)
        self.patch = patch.object(jobs, 'ROOT', self.root)
        self.patch.start()
        self.tasks = []

    async def asyncTearDown(self):
        for task in self.tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.patch.stop()
        self.temp.cleanup()

    def command(self, trial='same', suffix='', *extra):
        return [sys.executable, str(self.script), '--trial', trial,
                '--ready', str(self.root / ('ready' + suffix)),
                '--checkpoint', str(self.root / ('checkpoint' + suffix)), *extra]

    async def ready(self, suffix=''):
        async def wait():
            while not (self.root / ('ready' + suffix)).exists():
                await asyncio.sleep(.01)
        await asyncio.wait_for(wait(), 5)

    def launch(self, name, command, grace=2):
        task = asyncio.create_task(jobs.execute(name, command, [], container=False,
                                               cancel_grace_seconds=grace))
        self.tasks.append(task)
        return task

    async def test_graceful_cancel_checkpoint_and_restart(self):
        task = self.launch('budget02', self.command())
        await self.ready()
        task.cancel()
        await asyncio.sleep(.02)
        task.cancel()  # Cleanup must survive a second supervisor cancellation.
        with self.assertRaises(asyncio.CancelledError):
            await task
        record = json.loads((self.root / 'runs/jobs/budget02.json').read_text())
        self.assertEqual(record['status'], 'cancelled')
        self.assertTrue(record['cleanup']['verified'])
        self.assertEqual(record['returncode'], 0)
        self.assertFalse(jobs.process_live(record))
        self.assertEqual((self.root / 'checkpoint').read_text(), 'SIGTERM checkpoint complete')
        # A real second child on the same run can start only after the first is terminal.
        result = await asyncio.wait_for(jobs.execute('budget04', self.command('same', '2', '--finish'), [],
                                                    container=False, cancel_grace_seconds=2), 5)
        self.assertEqual(result['status'], 'process_succeeded')

    async def test_alias_job_cannot_write_live_training_run(self):
        task = self.launch('budget02', self.command())
        await self.ready()
        with self.assertRaisesRegex(RuntimeError, 'already supervised'):
            await jobs.execute('budget04', self.command('same', '2'), [], container=False)
        self.assertFalse((self.root / 'ready2').exists())
        self.assertFalse((self.root / 'runs/jobs/budget04.json').exists())
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_prior_live_child_blocks_restart_without_supervisor_lock(self):
        child = await asyncio.create_subprocess_exec(*self.command(), start_new_session=True)
        try:
            await self.ready()
            observed = jobs.process_identity(child.pid)
            write(self.root / 'runs/jobs/resources/train_same.json',
                  dict(observed, status='running', name='old', container=False))
            with self.assertRaisesRegex(RuntimeError, 'Existing live process'):
                await jobs.execute('new', self.command('same', '2'), [], container=False)
            self.assertFalse((self.root / 'ready2').exists())
        finally:
            if child.returncode is None:
                os.killpg(child.pid, signal.SIGTERM)
            await asyncio.wait_for(child.wait(), 5)

    async def test_ignoring_term_is_reaped_after_bounded_grace(self):
        task = self.launch('ignore', self.command('same', '', '--ignore'), grace=.2)
        await self.ready()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        record = json.loads((self.root / 'runs/jobs/ignore.json').read_text())
        self.assertTrue(record['cleanup']['verified'])
        self.assertEqual(record['returncode'], -signal.SIGKILL)
        self.assertFalse(jobs.process_live(record))
        self.assertLess(record['cleanup']['seconds'], 3)

    async def test_container_ownership_mismatch_is_never_stopped(self):
        record = dict(name='mine', container_name='named', container_token='secret')
        foreign = [dict(Name='/named', Id='foreign', Config=dict(Labels={
            'dh_scene.root': str(self.root), 'dh_scene.job': 'mine', 'dh_scene.token': 'other'}),
            State=dict(Running=True, ExitCode=0, Pid=42))]
        query = AsyncMock(return_value=(0, json.dumps(foreign), ''))
        with patch.object(jobs, 'docker_query', query):
            with self.assertRaisesRegex(RuntimeError, 'ownership mismatch'):
                await jobs.owned_container(record)
        query.assert_awaited_once_with('inspect', 'named')


class RealLedgerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='pipeline-ledger-', dir=PROJECT / 'audit')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.manifest = PROJECT / 'data/train.jsonl'
        cls.feature_receipt = json.loads((PROJECT / 'audit/features_ready.json').read_text())
        if cls.feature_receipt['status'] != 'passed':
            raise ValueError('Formal feature grouping has not passed its freeze gate')
        cls.assignments = Path(cls.feature_receipt['train_assignments_path'])
        cls.assignments_sha256 = hashlib.sha256(cls.assignments.read_bytes()).hexdigest()
        if cls.assignments_sha256 != cls.feature_receipt['train_assignments_sha256']:
            raise ValueError('Formal training assignments differ from their frozen SHA256')
        cls.input_rows = rows(cls.manifest)
        assigned = rows(cls.assignments)
        cls.groups = {r['pair_id']: int(r['group']) for r in assigned}
        if len(cls.groups) != len(assigned) or set(cls.groups) != {r['pair_id'] for r in cls.input_rows}:
            raise ValueError('Formal training assignments must cover each training pair exactly once')
        cls.k = len(set(cls.groups.values()))
        if set(cls.groups.values()) != set(range(cls.feature_receipt['k'])):
            raise ValueError('Formal group identities differ from the frozen expert count')
        cls.ledgers = {}

        async def build():
            limit = asyncio.Semaphore(3)
            async def one(passes, group):
                output = cls.root / f'{passes}_{group}.jsonl'
                command = [sys.executable, str(PROJECT / 'code/prepare_ledger.py'), '--manifest',
                           str(cls.manifest), '--output', str(output), '--passes', str(passes), '--seed', '1042']
                if group is not None:
                    command += ['--assignments', str(cls.assignments), '--group', str(group)]
                async with limit:
                    child = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.DEVNULL,
                                                                 stderr=asyncio.subprocess.PIPE)
                    _, error = await child.communicate()
                    if child.returncode:
                        raise RuntimeError(error.decode())
                cls.ledgers[passes, group] = rows(output)
            await asyncio.gather(*(one(passes, group) for passes in (2, 4, 8)
                                   for group in (None, *range(cls.k))))
        asyncio.run(build())
        if hashlib.sha256(cls.assignments.read_bytes()).hexdigest() != cls.assignments_sha256:
            raise ValueError('Formal assignments changed while generating test ledgers')
        print(json.dumps(dict(event='canonical_ledger_fixture', assignments=str(cls.assignments),
                              assignments_sha256=cls.assignments_sha256,
                              expert_pairs=dict(collections.Counter(cls.groups.values())),
                              budgets=[2, 4, 8])), flush=True)

    @classmethod
    def tearDownClass(cls):
        cls.ledgers.clear()
        cls.temp.cleanup()

    def test_exact_partition_order_identity_weight_epoch(self):
        def signature(row):
            return (row['global_position'], row['pair_id'], row['weight'], row['epoch'])
        count = len(self.input_rows)
        for passes in (2, 4, 8):
            uniform = self.ledgers[passes, None]
            bank = [r for group in range(self.k) for r in self.ledgers[passes, group]]
            self.assertEqual(sorted(map(signature, bank)), list(map(signature, uniform)))
            self.assertEqual([r['global_position'] for r in uniform], list(range(passes * count)))
            for group in range(self.k):
                self.assertTrue(all(self.groups[r['pair_id']] == group for r in self.ledgers[passes, group]))

    def test_extension_preserves_entire_ledger_prefix(self):
        for group in (None, *range(self.k)):
            for short, long in ((2, 4), (4, 8)):
                previous = self.ledgers[short, group]
                self.assertEqual(previous, self.ledgers[long, group][:len(previous)])

    def test_each_pair_once_per_pass_and_equal_physical_exposure_mass(self):
        uniform = self.ledgers[8, None]
        by_id = {r['pair_id']: r for r in self.input_rows}
        physical_count = len({r['exposure_key'] for r in self.input_rows})
        for epoch in range(8):
            current = [r for r in uniform if r['epoch'] == epoch]
            self.assertEqual(collections.Counter(r['pair_id'] for r in current), collections.Counter(by_id.keys()))
            mass = collections.defaultdict(float)
            for row in current:
                mass[by_id[row['pair_id']]['exposure_key']] += row['weight']
            self.assertEqual(len(mass), physical_count)
            self.assertTrue(all(abs(value - len(by_id) / physical_count) < 1e-12 for value in mass.values()))
            self.assertAlmostEqual(math.fsum(r['weight'] for r in current), len(by_id), places=8)


class BudgetRecovery(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='pipeline-budget-', dir=PROJECT / 'audit')
        self.root = Path(self.temp.name)
        self.patch = patch.object(pipeline, 'ROOT', self.root)
        self.patch.start()
        write(self.root / 'configs/base.json', {'test_fixture_only': True})
        write(self.root / 'configs/decisions.json', {'specialization': {'extension_relative_improvement': .005}})
        self.assignments = self.root / 'assignments.jsonl'
        self.group = {'a': 0, 'b': 1, 'c': 0, 'd': 1}
        self.assignments.write_text(''.join(json.dumps(dict(pair_id=key, group=value)) + '\n'
                                           for key, value in self.group.items()))

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def fixture(self, passes=2, improvement=True):
        for name in ('G_continue', 'E0', 'E1'):
            records = []
            for phase in (passes - 1, passes):
                values = []
                for key, group in self.group.items():
                    scene = 'A' if key != 'd' else 'B'
                    if name == 'G_continue':
                        score = .2 if scene == 'A' else .6
                    elif int(name[1:]) == group:
                        score = .3 if scene == 'A' else .7
                        if phase == passes and scene == 'B' and improvement:
                            score = .68
                    else:
                        score = .99
                    values.append(dict(pair_id=key, scene=scene, log=scene, lpips=score))
                records.append(dict(pass_end=True, **{'pass': phase}, pairs=values))
                target = self.root / 'runs' / name / f'pass_{phase:03d}.pt'
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b'unit test provenance fixture, not a model')
            (self.root / 'runs' / name / 'validation.jsonl').write_text(
                ''.join(json.dumps(record) + '\n' for record in records))

    def test_scene_equal_budget_math_and_persisted_replay(self):
        self.fixture()
        self.assertTrue(pipeline.budget_decision(2, 2, self.assignments))
        saved = json.loads((self.root / 'audit/budget_02.json').read_text())
        # Three A images and one B image: equal-scene routed means are .50 -> .49,
        # whereas a pair mean would be .40 -> .395 and yield a different percentage.
        self.assertAlmostEqual(saved['diagnostics']['1']['routed'], .50)
        self.assertAlmostEqual(saved['diagnostics']['2']['routed'], .49)
        self.assertAlmostEqual(saved['relative_improvement']['routed'], .02)
        self.assertAlmostEqual(saved['relative_improvement']['uniform'], 0)
        self.assertTrue(pipeline.budget_decision(2, 2, self.assignments))
        (self.root / 'runs/E0/pass_002.pt').write_bytes(b'changed provenance fixture')
        with self.assertRaisesRegex(ValueError, 'changed under re-evaluation'):
            pipeline.budget_decision(2, 2, self.assignments)

    def test_no_improvement_and_declared_budget_cap_stop(self):
        self.fixture(improvement=False)
        self.assertFalse(pipeline.budget_decision(2, 2, self.assignments))
        self.fixture(passes=8, improvement=True)
        self.assertFalse(pipeline.budget_decision(8, 2, self.assignments))


if __name__ == '__main__':
    unittest.main(verbosity=2)
