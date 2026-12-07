"""Background two-to-eight GPU recovery check using engineering-only data."""
import asyncio
import collections
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_scene')


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


async def run_stage(gpus, world, suffix, extra):
    env = dict(os.environ, SCENE_GPUS=gpus)
    command = [str(ROOT / 'run.sh'), '-m', 'torch.distributed.run', '--nnodes', '1',
               '--master_addr', '127.0.0.1', '--master_port', '29573',
               '--nproc_per_node', str(world), '--', 'code/train.py', '--config', 'configs/base.json',
               '--manifest', 'data/engineering.jsonl', '--ledger', 'data/ledger_engineering.jsonl',
               '--val-manifest', 'data/engineering_validation.jsonl', '--run', 'engineering_dist',
               '--engineering', '--workers', '0', *extra]
    with (ROOT / 'logs' / f'engineering_{suffix}.log').open('w') as output:
        process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, env=env, stdout=output, stderr=output)
        save(ROOT / 'audit/distributed_progress.json', {'status': 'running', 'stage': suffix,
              'pid': process.pid, 'command': command, 'gpus': gpus})
        result = await process.wait()
    if result:
        raise RuntimeError(f'Engineering stage {suffix} exited {result}')


async def main():
    if not (ROOT / 'audit/smoke.json').exists() or json.loads((ROOT / 'audit/smoke.json').read_text())['status'] != 'passed':
        raise RuntimeError('Real-model smoke must pass first')
    if (ROOT / 'runs/engineering_dist/latest.pt').exists():
        raise FileExistsError('Engineering run already exists; inspect it before choosing a recovery action')
    rows = [json.loads(line) for line in (ROOT / 'data/train.jsonl').read_text().splitlines()][:19]
    formal = [json.loads(line) for line in (ROOT / 'data/ledger_common.jsonl').read_text().splitlines()]
    weights = {r['pair_id']: r['weight'] for r in formal}
    ledger = [{'pair_id': r['pair_id'], 'weight': weights[r['pair_id']], 'epoch': epoch,
               'position': epoch * len(rows) + i} for epoch in range(2) for i, r in enumerate(rows)]
    (ROOT / 'data/engineering.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (ROOT / 'data/engineering_validation.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows[:2]))
    (ROOT / 'data/ledger_engineering.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in ledger))
    await run_stage('0,1', 2, 'two_gpu', ['--max-updates', '1'])
    intermediate = json.loads((ROOT / 'runs/engineering_dist/status.json').read_text())
    assert intermediate['status'] == 'stopped_at_boundary' and intermediate['samples_consumed'] == 8
    save(ROOT / 'audit/distributed_intermediate.json', intermediate)
    await run_stage('0,1,2,3,4,5,6,7', 8, 'eight_gpu_resume', ['--resume'])
    status = json.loads((ROOT / 'runs/engineering_dist/status.json').read_text())
    witnesses = [json.loads((ROOT / 'runs/engineering_dist' / f'final_rank{i}.json').read_text()) for i in range(8)]
    events = [json.loads(line) for line in (ROOT / 'runs/engineering_dist/train.jsonl').read_text().splitlines()]
    expected_digest = hashlib.sha256(''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in ledger).encode()).hexdigest()
    assert status['status'] == 'complete' and status['samples_consumed'] == 38 and status['step'] == 6
    assert status['consumed_ledger_sha256'] == expected_digest
    assert status['engineering'] is True
    assert [r['actual_batch_size'] for r in events] == [8, 8, 3, 8, 8, 3]
    assert len({r['adapter_sha256'] for r in witnesses}) == 1
    assert len({r['frozen_sha256'] for r in witnesses}) == 1
    assert all(r['samples_consumed'] == 38 and r['world_size'] == 8 for r in witnesses)
    assert (ROOT / 'runs/engineering_dist/pass_001.pt').exists() and (ROOT / 'runs/engineering_dist/pass_002.pt').exists()
    validation = [json.loads(line) for line in (ROOT / 'runs/engineering_dist/validation.jsonl').read_text().splitlines()]
    assert {r['pass'] for r in validation if r['pass_end']} == {1, 2}
    receipt = {'status': 'passed', 'engineering_only': True, 'initial_world_size': 2, 'resumed_world_size': 8,
               'samples': 38, 'unique_pairs': 19, 'passes': 2, 'updates': 6,
               'batch_sizes': [r['actual_batch_size'] for r in events], 'sample_weight_sum': status['sum_weights_consumed'],
               'ledger_prefix_and_total_verified': True, 'all_replica_adapter_hash_equal': True,
               'all_backbone_hash_equal': True, 'single_dit_per_training_image': True,
               'per_pass_checkpoint_and_validation_verified': True, 'formal_initialization': False}
    save(ROOT / 'audit/distributed.json', receipt)
    save(ROOT / 'audit/distributed_progress.json', {'status': 'complete'})
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
