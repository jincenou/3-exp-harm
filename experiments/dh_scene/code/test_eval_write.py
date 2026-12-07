"""Real CPU processes reproduce PID collisions and verify atomic PNG publication."""
import ast
import asyncio
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'audit/eval_write_fix'


def load_writer(path):
    # Execute the unchanged production function without importing GPU model code.
    tree = ast.parse(Path(path).read_text())
    definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'save_rgb')
    module = ast.Module(body=[definition], type_ignores=[])
    namespace = dict(Path=Path, Image=Image, tempfile=tempfile,
                     os=types.SimpleNamespace(getpid=lambda: 1, fdopen=os.fdopen))
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['save_rgb']


def writer_process(source, target, barrier, results, index, rounds):
    torch.set_num_threads(1)
    save = load_writer(source)
    tensor = torch.full((3, 96, 128), (index + 1) * 2 / 10 - 1)
    original = Image.Image.save
    def synchronized(image, *args, **kwargs):
        original(image, *args, **kwargs)
        barrier.wait(timeout=20)  # All writers encoded before any writer publishes.
    with patch.object(Image.Image, 'save', synchronized):
        try:
            for _ in range(rounds):
                save(tensor, target)
            results.put(dict(worker=index, status='passed', actual_pid=os.getpid(), writes=rounds))
        except Exception as error:
            barrier.abort()
            results.put(dict(worker=index, status='error', actual_pid=os.getpid(),
                             error_type=type(error).__name__, error=str(error)))


def reader_process(target, stop, results):
    reads = 0
    try:
        while not stop.is_set():
            if not Path(target).exists():
                time.sleep(.001)
                continue
            with Image.open(target) as image:
                image.load()
                array = np.asarray(image)
            if array.shape != (96, 128, 3) or not np.all(array == array[0, 0, 0]):
                raise AssertionError('Reader saw an incomplete or interleaved image')
            reads += 1
        results.put(dict(role='reader', status='passed', reads=reads))
    except Exception as error:
        results.put(dict(role='reader', status='error', error_type=type(error).__name__, error=str(error)))


async def join_owned(processes):
    await asyncio.gather(*(asyncio.to_thread(process.join, 40) for process in processes))
    stuck = [process for process in processes if process.is_alive()]
    if stuck:
        for process in stuck:
            process.terminate()
        await asyncio.gather(*(asyncio.to_thread(process.join, 5) for process in stuck))
        raise AssertionError('CPU write-test process did not finish within its deadline')


def concurrent_write(source, target, count, rounds):
    context = mp.get_context('fork')
    barrier, results, stop = context.Barrier(count), context.Queue(), context.Event()
    reader = context.Process(target=reader_process, args=(str(target), stop, results))
    writers = [context.Process(target=writer_process,
               args=(str(source), str(target), barrier, results, index, rounds)) for index in range(count)]
    reader.start()
    try:
        [process.start() for process in writers]
        asyncio.run(join_owned(writers))
    finally:
        stop.set()
        asyncio.run(join_owned([reader]))
    return [results.get(timeout=5) for _ in range(count + 1)]


class AtomicImages(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='atomic-', dir=EVIDENCE)
        self.path = Path(self.temp.name) / 'shared.png'

    def tearDown(self):
        self.temp.cleanup()

    def test_prior_code_reproduces_same_namespace_pid_collision(self):
        observed = concurrent_write(EVIDENCE / 'evaluate_before.py', self.path, 2, 1)
        failures = [row for row in observed if row.get('error_type') == 'FileNotFoundError']
        self.assertGreaterEqual(len(failures), 1)
        (EVIDENCE / 'cpu_before.json').write_text(json.dumps(observed, indent=2) + '\n')

    def test_eight_writers_and_reader_observe_complete_images(self):
        observed = concurrent_write(ROOT / 'code/evaluate.py', self.path, 8, 24)
        self.assertEqual([row for row in observed if row['status'] != 'passed'], [])
        self.assertEqual(sum(row.get('writes', 0) for row in observed), 192)
        self.assertEqual(len({row['actual_pid'] for row in observed if 'actual_pid' in row}), 8)
        self.assertGreater(next(row['reads'] for row in observed if row.get('role') == 'reader'), 0)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        with Image.open(self.path) as image:
            image.verify()
        (EVIDENCE / 'cpu_after.json').write_text(json.dumps(observed, indent=2) + '\n')

    def test_encode_failure_retains_prior_image_and_removes_temp(self):
        Image.new('RGB', (128, 96), (17, 17, 17)).save(self.path)
        before = hashlib.sha256(self.path.read_bytes()).hexdigest()
        writer = load_writer(ROOT / 'code/evaluate.py')
        def fail(image, stream, **unused):
            stream.write(b'partial PNG')
            raise OSError('injected write failure')
        with patch.object(Image.Image, 'save', fail), self.assertRaisesRegex(OSError, 'injected'):
            writer(torch.zeros(3, 96, 128), self.path)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


if __name__ == '__main__':
    unittest.main(verbosity=2)
