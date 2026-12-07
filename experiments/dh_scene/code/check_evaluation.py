"""Real engineering evaluation, missing-visual recovery and identity rejection."""
import asyncio
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_scene')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


async def evaluate(label, extra, suffix, expected=0):
    command = [str(ROOT / 'run.sh'), 'code/evaluate.py', '--manifest', 'data/eval_engineering.jsonl',
               '--split', 'engineering', '--label', label, *extra]
    with (ROOT / 'logs' / f'eval_check_{suffix}.log').open('w') as output:
        process = await asyncio.create_subprocess_exec(*command, env=dict(os.environ, SCENE_GPUS='7'),
                  cwd=ROOT, stdout=output, stderr=output)
        code = await process.wait()
    if (code == 0) != (expected == 0):
        raise RuntimeError(f'Evaluation {suffix} exit {code}, expected success={expected == 0}')
    if expected and 'Evaluation identity changed' not in (ROOT / 'logs' / f'eval_check_{suffix}.log').read_text():
        raise AssertionError('Changed-identity check failed for a different reason')


def records(label):
    root = ROOT / 'runs/evaluation/engineering' / label / 'shard_00'
    status = json.loads((root / 'status.json').read_text())
    if status['status'] != 'complete' or status['done'] != 4:
        raise AssertionError('Engineering evaluation incomplete')
    return {p.stem: json.loads(p.read_text()) for p in (root / 'records').glob('*.json')}


async def main():
    labels = ['check_v2_B0', 'check_v2_adapter', 'check_v2_mixture']
    adapter = 'runs/engineering_dist/final.pt'
    await evaluate(labels[0], [], 'B0')
    await evaluate(labels[1], ['--checkpoint', adapter], 'adapter')
    await evaluate(labels[2], ['--bank', adapter, adapter, '--mode', 'mean'], 'mixture')
    outputs = {label: records(label) for label in labels}
    rows = [json.loads(line) for line in (ROOT / 'data/eval_engineering.jsonl').read_text().splitlines()]
    ids = {r['pair_id'] for r in rows}
    for label, result in outputs.items():
        assert set(result) == ids
        assert all(r['dit_calls'] == 1 for r in result.values())
        for row in rows:
            record = result[row['pair_id']]
            assert record['asset_visible'] == row['asset_visible']
            if not row['asset_visible']:
                assert record['roi'] is None and all(record['asset_' + field] is None for field in ('lpips', 'psnr', 'ssim'))
    assert any(row['lpips'] > .3 for row in outputs[labels[0]].values()), 'Engineering night score must demonstrate LPIPS is not clipped to training limit'
    mixture_errors = {field: max(abs(outputs[labels[1]][key][field] - outputs[labels[2]][key][field]) for key in ids)
                      for field in ('lpips', 'psnr', 'ssim')}
    assert max(mixture_errors.values()) < 1e-6
    # Move one engineering-only PNG aside; the resumed evaluator must recreate it.
    witness = rows[0]['pair_id']
    visual = ROOT / 'visuals/engineering' / labels[0] / (witness + '.png')
    before = sha(visual)
    backup = visual.with_suffix('.recovery_witness.png')
    if backup.exists():
        raise FileExistsError('Visual recovery witness already exists')
    visual.rename(backup)
    gt_visual = ROOT / 'visuals/engineering/gt' / (witness + '.png')
    gt_before = sha(gt_visual)
    gt_backup = gt_visual.with_suffix('.gt_recovery_witness.png')
    if gt_backup.exists():
        raise FileExistsError('GT recovery witness already exists')
    gt_visual.rename(gt_backup)
    await evaluate(labels[0], [], 'resume_missing_visual')
    assert sha(visual) == before
    assert sha(gt_visual) == gt_before
    # Changing a method under the same label must be rejected before inference.
    await evaluate(labels[0], ['--checkpoint', adapter], 'reject_identity_change', expected=1)
    receipt = {'status': 'passed', 'engineering_only': True, 'pairs': 4,
               'methods': labels, 'single_dit_verified': True,
               'empty_roi_is_null': True, 'unclipped_lpips_observed': True,
               'identical_expert_mixture_metric_max_errors': mixture_errors,
               'missing_visual_recreated_identically': True, 'missing_gt_with_existing_input_recreated': True,
               'changed_identity_rejected': True,
               'manifest_sha256': sha(ROOT / 'data/eval_engineering.jsonl'),
               'evaluator_sha256': sha(ROOT / 'code/evaluate.py')}
    (ROOT / 'audit/evaluation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
