"""Finish G, run matched specialization budgets concurrently, then full validation.

Later test and confirmation decisions are deliberately based on the saved complete
validation evidence, not an unconditional launch of every possible architecture.
"""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from jobs import ROOT, execute, save_json


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def state(phase, **values):
    save_json(ROOT / 'runs/pipeline.json', dict(phase=phase, supervisor_pid=os.getpid(),
                                              epoch=time.time(), **values))


async def wait_common():
    """Check both the child handle and its artifacts, never restart on a timeout."""
    while True:
        training = ROOT / 'runs/G/status.json'
        job = ROOT / 'runs/jobs/train_G.json'
        if job.exists():
            live = read_json(job)
            if live['status'] in ('failed', 'cancelled'):
                raise RuntimeError('Common training process failed')
            if live['status'] == 'process_succeeded':
                if not training.exists() or read_json(training)['status'] != 'complete':
                    raise RuntimeError('Common process exited without a completed training artifact')
                return
            if live['status'] == 'running':
                try:
                    os.kill(int(live['pid']), 0)
                except ProcessLookupError as error:
                    # Give the parent one polling interval to commit its terminal result.
                    await asyncio.sleep(5)
                    updated = read_json(job)
                    if updated['status'] == 'running':
                        raise RuntimeError('Common child handle disappeared without a terminal receipt') from error
                    continue
        else:
            raise RuntimeError('Common training has no observed process handle')
        state('waiting_for_common', training=read_json(training) if training.exists() else None,
              child_pid=live['pid'])
        await asyncio.sleep(30)


async def verify_run(name, ledger):
    await execute('verify_' + name, ['code/verify_train.py', '--run', name, '--ledger', ledger], [0])
    receipt = read_json(ROOT / 'audit' / ('train_' + name + '.json'))
    if receipt['status'] != 'passed':
        raise RuntimeError(f'Training artifact verification failed: {name}')


async def make_ledger(passes, group=None, assignments=None):
    suffix = f'bank_{group}' if group is not None else 'uniform'
    output = ROOT / 'data' / f'ledger_{suffix}_{passes:02d}.jsonl'
    command = ['/mnt/ojc/miniconda3/bin/python', 'code/prepare_ledger.py', '--manifest', str(ROOT / 'data/train.jsonl'),
               '--output', str(output), '--passes', str(passes), '--seed', '1042']
    if assignments:
        command += ['--assignments', str(assignments)]
    if group is not None:
        command += ['--group', str(group)]
    await execute(f'ledger_{suffix}_{passes:02d}', command, [], container=False)
    return output


async def train_branch(name, ledger, devices, passes):
    run = ROOT / 'runs' / name
    identity = run / 'status.json'
    arguments = ['-m', 'torch.distributed.run', '--nnodes=1', '--master_addr=127.0.0.1',
                 '--master_port=29572', '--nproc_per_node=4', '--', 'code/train.py',
                 '--config', 'configs/base.json', '--manifest', 'data/train.jsonl',
                 '--ledger', str(ledger), '--trial', name, '--init', 'runs/G/final.pt',
                 '--val-manifest', 'data/val.jsonl']
    if (run / 'latest.pt').exists():
        status = read_json(identity)
        effective = read_json(run / 'effective.json')
        if effective['ledger_sha256'] == sha(ledger) and status['status'] == 'complete':
            await verify_run(name, ledger)
            return
        arguments += ['--resume']
        if effective['ledger_sha256'] != sha(ledger):
            if status['status'] != 'complete':
                raise RuntimeError('Cannot extend an unfinished shorter branch')
            arguments += ['--extend-ledger']
    await execute(f'train_{name}_{passes:02d}', arguments, devices)
    await verify_run(name, ledger)


def last_pass_rows(name, pass_number):
    records = [json.loads(line) for line in (ROOT / 'runs' / name / 'validation.jsonl').read_text().splitlines()]
    matches = [row for row in records if row['pass_end'] and row['pass'] == pass_number]
    if not matches:
        raise ValueError(f'Missing complete pass validation: {name}, {pass_number}')
    result = {row['pair_id']: row for row in matches[-1]['pairs']}
    if len(result) != len(matches[-1]['pairs']):
        raise ValueError('Duplicate diagnostic validation identifiers')
    return result


def scene_mean(rows):
    scenes = sorted({row['scene'] for row in rows})
    return sum(sum(row['lpips'] for row in rows if row['scene'] == scene) /
               sum(row['scene'] == scene for row in rows) for scene in scenes) / len(scenes)


def budget_decision(passes, k, assignments):
    groups = {row['pair_id']: int(row['group']) for row in map(json.loads, Path(assignments).read_text().splitlines())}
    results = {}
    for phase in (passes - 1, passes):
        uniform = last_pass_rows('G_continue', phase)
        experts = [last_pass_rows(f'E{index}', phase) for index in range(k)]
        if any(set(expert) != set(uniform) for expert in experts):
            raise ValueError('Validation diagnostics differ across branch checkpoints')
        routed = [experts[groups[pair_id]][pair_id] for pair_id in uniform]
        results[str(phase)] = dict(uniform=scene_mean(list(uniform.values())), routed=scene_mean(routed))
    threshold = read_json(ROOT / 'configs/decisions.json')['specialization']['extension_relative_improvement']
    gains = {method: (results[str(passes - 1)][method] - results[str(passes)][method]) / results[str(passes - 1)][method]
             for method in ('uniform', 'routed')}
    extend = passes < 8 and any(gain > threshold for gain in gains.values())
    provenance = dict(config_sha256=sha(ROOT / 'configs/base.json'),
                      policy_sha256=sha(ROOT / 'configs/decisions.json'),
                      assignments_sha256=sha(assignments),
                      checkpoint_sha256={f'{name}/pass_{phase:03d}.pt': sha(ROOT / 'runs' / name / f'pass_{phase:03d}.pt')
                                         for name in ['G_continue', *(f'E{index}' for index in range(k))]
                                         for phase in (passes - 1, passes)})
    receipt = dict(passes=passes, diagnostics=results, relative_improvement=gains, provenance=provenance,
                   threshold=threshold, extend_both=extend, test_used=False,
                   scope='fixed scene-balanced validation diagnostic; no checkpoint reversal')
    path = ROOT / 'audit' / f'budget_{passes:02d}.json'
    if path.exists() and read_json(path) != receipt:
        raise ValueError('An existing budget decision changed under re-evaluation')
    save_json(path, receipt)
    return extend


async def specialization(passes, k, train_assignments, val_assignments):
    state('specialization', passes=passes, experts=k)
    plan_path = ROOT / 'runs/specialization_plan.json'
    identity = dict(config_sha256=sha(ROOT / 'configs/base.json'), policy_sha256=sha(ROOT / 'configs/decisions.json'),
                    common_sha256=sha(ROOT / 'runs/G/final.pt'), features_ready_sha256=sha(ROOT / 'audit/features_ready.json'),
                    train_assignments_sha256=sha(train_assignments), val_assignments_sha256=sha(val_assignments), k=k)
    if plan_path.exists():
        previous = read_json(plan_path)
        if previous['identity'] != identity or previous['target_passes'] > passes:
            raise ValueError('Specialization identity changed or requested budget would move backwards')
    save_json(plan_path, dict(identity=identity, target_passes=passes))
    ledgers = await asyncio.gather(make_ledger(passes), *(make_ledger(passes, index, train_assignments) for index in range(k)))
    uniform_count = read_json(ledgers[0].with_suffix('.receipt.json'))['samples']
    bank_count = sum(read_json(path.with_suffix('.receipt.json'))['samples'] for path in ledgers[1:])
    if uniform_count != bank_count:
        raise ValueError('Expert bank and uniform model sample budgets differ')
    def entries(path):
        return [json.loads(line) for line in Path(path).read_text().splitlines()]
    def signature(entry):
        return entry['global_position'], entry['pair_id'], entry['weight'], entry['epoch']
    uniform_entries = list(map(signature, entries(ledgers[0])))
    bank_entries = sorted(signature(entry) for path in ledgers[1:] for entry in entries(path))
    if bank_entries != uniform_entries:
        raise ValueError('Expert bank does not exactly partition the uniform sample/weight ledger')
    async def experts_at(index):
        if index == k:
            return
        await train_branch(f'E{index}', ledgers[index + 1], [4, 5, 6, 7], passes)
        await experts_at(index + 1)
    await asyncio.gather(train_branch('G_continue', ledgers[0], [0, 1, 2, 3], passes), experts_at(0))
    extend = budget_decision(passes, k, val_assignments)
    if extend:
        return await specialization(passes * 2, k, train_assignments, val_assignments)
    return passes


async def validate_all(k, router_metadata, assignments, passes):
    bank = [str(ROOT / 'runs' / f'E{index}' / 'final.pt') for index in range(k)]
    methods = [('B0', []), ('G_continue', ['--checkpoint', 'runs/G_continue/final.pt'])]
    methods += [(f'E{index}', ['--checkpoint', f'runs/E{index}/final.pt']) for index in range(k)]
    methods += [('mean', ['--bank', *bank, '--mode', 'mean']),
                ('routed', ['--bank', *bank, '--mode', 'routed', '--router', str(router_metadata)]),
                ('permuted', ['--bank', *bank, '--mode', 'permuted', '--router', str(router_metadata)])]
    queue = asyncio.Queue()
    for label, options in methods:
        for shard in range(4):
            queue.put_nowait((label, shard, options))
    async def worker(device):
        while not queue.empty():
            label, shard, options = queue.get_nowait()
            arguments = ['code/evaluate.py', '--manifest', 'data/val.jsonl', '--split', 'val', '--label', label,
                         '--shard', str(shard), '--shards', '4', '--assignments', str(assignments), *options]
            await execute(f'val_{label}_{shard:02d}', arguments, [device])
            queue.task_done()
    state('full_validation', methods=[label for label, _ in methods], passes=passes)
    await asyncio.gather(*(worker(device) for device in range(8)))
    labels = [label for label, _ in methods]
    await execute('analyze_val', ['code/analyze.py', '--split', 'val', '--manifest', 'data/val.jsonl',
                                '--labels', *labels, '--baseline', 'G_continue', '--expert-labels',
                                *(f'E{index}' for index in range(k)), '--assignments', str(assignments)], [0])
    audit = read_json(ROOT / 'reports/analysis/val/final/audit.json')
    if audit['status'] != 'passed':
        raise RuntimeError('Complete validation aggregation failed')
    state('validation_complete', methods=labels, passes=passes,
          analysis='reports/analysis/val/final/summary.json',
          next='Review actual complementary-specialization evidence; execute predeclared confirmation controls if warranted; freeze final method family before complete test')


async def main():
    lock_path = ROOT / 'runs/continuation.lock'
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(str(os.getpid()))
        lock.flush()
        await wait_common()
        await verify_run('G', ROOT / 'data/ledger_common.jsonl')
        ready_path = ROOT / 'audit/features_ready.json'
        if not ready_path.exists():
            raise RuntimeError('Input grouping has not passed its complete validation gate')
        ready = read_json(ready_path)
        if ready['status'] != 'passed':
            raise RuntimeError('Input grouping gate was not passed')
        if sha(ready['router_metadata_path']) != ready['router_metadata_sha256'] or sha(ready['router_npz_path']) != ready['router_npz_sha256']:
            raise ValueError('Frozen representation or centroids changed')
        if sha(ready['train_assignments_path']) != ready['train_assignments_sha256'] or sha(ready['val_assignments_path']) != ready['val_assignments_sha256']:
            raise ValueError('Frozen group assignments changed')
        plan_path = ROOT / 'runs/specialization_plan.json'
        initial_budget = read_json(plan_path)['target_passes'] if plan_path.exists() else 2
        if initial_budget not in (2, 4, 8):
            raise ValueError('Stored specialization budget is outside the predeclared schedule')
        passes = await specialization(initial_budget, ready['k'], ready['train_assignments_path'], ready['val_assignments_path'])
        await validate_all(ready['k'], ready['router_metadata_path'], ready['val_assignments_path'], passes)


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except Exception as error:
        state('failed', error_type=type(error).__name__, error=str(error))
        raise
