"""Reuse GPUs released by the tail of the primary scan for approved val work."""
import asyncio
import fcntl
import json
import shutil
import time
import launch

ROOT = launch.ROOT
GPUS = [0, 1, 2, 3, 5, 6, 7]


def read(path):
    return json.loads(path.read_text())


async def main():
    assert read(ROOT / 'audit/execution_approval.json')['execution_approved']
    assert read(ROOT / 'runs/queue.json')['stage'] == 'single_test'
    # The main coordinator has already dispatched its entire 16-job queue.
    jobs = [read(ROOT / 'runs/jobs' / f'single_test_{s:02d}.json') for s in range(16)]
    running = [job for job in jobs if job['status'] == 'running']
    assert running and all(job['gpu'] not in GPUS for job in running)
    assert all(job['status'] in ('complete', 'running') for job in jobs)
    todo = asyncio.Queue()
    for shard in range(8):
        todo.put_nowait(shard)
    launch.save(ROOT / 'runs/controlled_val_prefill.json', dict(status='running', gpus=GPUS, started=time.time()))

    async def worker(gpu):
        while not todo.empty():
            # Do not dispatch further work once the main coordinator changes stage.
            if read(ROOT / 'runs/queue.json')['stage'] != 'single_test':
                return
            info = await launch.resources()
            if info[gpu]['free_mib'] < 18000:
                return
            assert shutil.disk_usage(ROOT).free >= 10 * 1024**3
            try:
                shard = todo.get_nowait()
            except asyncio.QueueEmpty:
                return
            await launch.run(f'controlled_val_{shard}',
                             ['code/controlled.py', '--split', 'val', '--shard-index', shard, '--shard-count', 8], gpu)
            todo.task_done()

    results = await asyncio.gather(*(worker(gpu) for gpu in GPUS), return_exceptions=True)
    failures = [str(result) for result in results if isinstance(result, BaseException)]
    launch.save(ROOT / 'runs/controlled_val_prefill.json', dict(status='failed' if failures else 'finished',
                gpus=GPUS, queued_shards_remaining=todo.qsize(), errors=failures, finished=time.time(),
                continuation='Regular supplemental coordinator verifies/reuses completed shard identities'))
    if failures:
        raise RuntimeError(failures)


if __name__ == '__main__':
    lock = (ROOT / 'runs/controlled_val_prefill.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(main())
