"""Small independent FID queue; does not change the original experiment queue."""
import asyncio
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
GPUS = list(range(8))
VARIANTS = ['gt', 'input'] + [f'tau_{t}' for t in [50, 100, 175, 250, 350, 500, 750]]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def status(stage, **kwargs):
    value = {'stage': stage, 'updated_epoch': time.time(), **kwargs}
    save(ROOT / 'runs/fid/queue.json', value)
    print(json.dumps(value), flush=True)


async def run(name, arguments, gpu=None):
    marker = ROOT / 'runs/fid/jobs' / f'{name}.json'
    identity = {'args': arguments, 'script_sha256': sha(ROOT / arguments[0]),
                'runner_sha256': sha(ROOT / 'fid_run.sh'),
                'protocol_sha256': sha(ROOT / 'audit/fid/protocol.json')}
    if marker.exists():
        old = json.loads(marker.read_text())
        if old.get('status') == 'complete' and old.get('identity') == identity:
            print(json.dumps({'job': name, 'event': 'reuse_complete'}), flush=True)
            return
    env = dict(os.environ, DH_GPUS='none' if gpu is None else f'device={gpu}',
               OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', OMP_NUM_THREADS='4')
    command = [str(ROOT / 'fid_run.sh'), *arguments]
    with (ROOT / 'logs/fid' / f'{name}.log').open('a') as log:
        proc = await asyncio.create_subprocess_exec(*command, cwd=ROOT, env=env,
                                                  stdout=log, stderr=asyncio.subprocess.STDOUT)
        save(marker, {'status': 'running', 'identity': identity, 'pid': proc.pid,
                      'gpu': gpu, 'started_epoch': time.time()})
        print(json.dumps({'job': name, 'event': 'start', 'gpu': gpu}), flush=True)
        result = await proc.wait()
    save(marker, {'status': 'complete' if result == 0 else 'failed', 'identity': identity,
                  'gpu': gpu, 'returncode': result, 'finished_epoch': time.time()})
    if result:
        raise RuntimeError(f'{name} failed: logs/fid/{name}.log')
    print(json.dumps({'job': name, 'event': 'complete', 'gpu': gpu}), flush=True)


async def free_memory():
    proc = await asyncio.create_subprocess_exec(
        'nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits',
        stdout=asyncio.subprocess.PIPE)
    output, _ = await proc.communicate()
    if proc.returncode:
        raise RuntimeError('nvidia-smi failed')
    return {int(a): int(b) for a, b in (line.split(',') for line in output.decode().splitlines())}


async def extract(split):
    status(f'extract_{split}', variants=VARIANTS, gpus=GPUS)
    queue = asyncio.Queue()
    for variant in VARIANTS:
        queue.put_nowait(variant)

    async def worker(gpu):
        while not queue.empty():
            if (await free_memory())[gpu] < 6000:
                print(json.dumps({'event': 'wait_memory', 'gpu': gpu}), flush=True)
                await asyncio.sleep(30)
                continue
            try:
                variant = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            await run(f'{split}_{variant}', ['code/fid_extract.py', '--split', split,
                       '--variant', variant, '--batch-size', '32'], gpu)
    results = await asyncio.gather(*(worker(g) for g in GPUS), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def main():
    await extract('val')
    status('select_val')
    await run('select_val', ['code/fid_analyze.py', '--select-val'])
    await extract('test')
    status('report')
    await run('report', ['code/fid_analyze.py', '--report'])
    status('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--extract-val-only', action='store_true')
    options = parser.parse_args()
    lock = (ROOT / 'runs/fid/coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        if options.extract_val_only:
            asyncio.run(extract('val'))
            status('val_features_ready')
        else:
            asyncio.run(main())
    except Exception as error:
        status('failed', error=str(error))
        raise
