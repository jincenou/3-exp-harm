"""CPU verification of completed training, exact ledger and per-rank witnesses."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import torch

ROOT = Path('/mnt/ojc/workplace2/dh_scene')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--ledger', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/base.json'))
    parser.add_argument('--manifest')
    parser.add_argument('--val-manifest', default=str(ROOT / 'data/val.jsonl'))
    parser.add_argument('--output')
    args = parser.parse_args()
    run = ROOT / 'runs' / args.run
    output = Path(args.output) if args.output else ROOT / 'audit' / f'train_{args.run}.json'
    cfg = json.loads(resolve(args.config).read_text())
    effective = json.loads((run / 'effective.json').read_text())
    status = json.loads((run / 'status.json').read_text())
    if status['status'] != 'complete':
        raise ValueError('Training is not terminal-complete')
    manifest = resolve(args.manifest or effective['manifest'])
    val_manifest = resolve(args.val_manifest)
    rows = read_jsonl(manifest)
    row_map = {r['pair_id']: r for r in rows}
    if len(row_map) != len(rows):
        raise ValueError('Duplicate manifest ID')
    ledger_path = resolve(args.ledger)
    ledger = read_jsonl(ledger_path)
    if not ledger:
        raise ValueError('Empty sample ledger')
    for entry in ledger:
        if entry['pair_id'] not in row_map or not math.isfinite(entry['weight']) or entry['weight'] <= 0:
            raise ValueError('Invalid ledger entry')
    batches = []
    pass_ends = {}
    cursor, prior_epoch = 0, -1
    digest = hashlib.sha256()
    prefix_hashes = {}
    while cursor < len(ledger):
        epoch = int(ledger[cursor]['epoch'])
        if epoch <= prior_epoch:
            raise ValueError('Ledger epochs are not increasing contiguous blocks')
        stop = cursor + 1
        while stop < len(ledger) and int(ledger[stop]['epoch']) == epoch:
            stop += 1
        for first in range(cursor, stop, cfg['effective_batch']):
            last = min(first + cfg['effective_batch'], stop)
            batches.append((first, last, epoch + 1, last == stop))
        for entry in ledger[cursor:stop]:
            digest.update((json.dumps(entry, sort_keys=True, separators=(',', ':')) + '\n').encode())
        prefix_hashes[stop] = digest.hexdigest()
        pass_ends[epoch + 1] = (len(batches), stop)
        cursor, prior_epoch = stop, epoch
    final = torch.load(run / 'final.pt', map_location='cpu', weights_only=False)
    latest = torch.load(run / 'latest.pt', map_location='cpu', weights_only=False)
    identity = final['identity']
    members_by_epoch = defaultdict(list)
    for entry in ledger:
        members_by_epoch[int(entry['epoch'])].append(entry['pair_id'])
    member_sets = [set(members) for members in members_by_epoch.values()]
    if any(len(members) != len(set(members)) for members in members_by_epoch.values()) or any(members != member_sets[0] for members in member_sets):
        raise ValueError('Each pass must cover the same fixed member set exactly once')
    if not identity['engineering']:
        exposures = Counter(row['exposure_key'] for row in rows)
        normalization = len(rows) / len(exposures)
        for entry in ledger:
            expected_weight = normalization / exposures[row_map[entry['pair_id']]['exposure_key']]
            if not math.isclose(entry['weight'], expected_weight, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Formal sample weight differs from the shared full-training exposure policy')
    expected = {'config_sha256': sha(resolve(args.config)), 'manifest_sha256': sha(manifest),
                'ledger_sha256': sha(ledger_path), 'validation_manifest_sha256': sha(val_manifest),
                'run': args.run}
    for name, value in expected.items():
        if identity[name] != value:
            raise ValueError(f'Final identity mismatch: {name}')
    if sha(cfg['checkpoint']) != cfg['checkpoint_sha256']:
        raise ValueError('Official model identity changed')
    init_path = effective.get('init')
    if identity['init_sha256'] != (sha(resolve(init_path)) if init_path else None):
        raise ValueError('Common initialization file identity changed')
    rank = int(identity['rank'])
    pattern = re.compile(r'unet\.dit\.blocks\.(4|9|14|19)\.(?:_checkpoint_wrapped_module\.)?mlp\.layer2\.(a|b)$')
    if len(final['adapter']) != 8:
        raise ValueError('Expected exactly eight adapter factors')
    locations = set()
    for name, value in final['adapter'].items():
        match = pattern.fullmatch(name)
        if not match or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f'Invalid adapter tensor: {name}')
        locations.add((int(match[1]), match[2]))
        if tuple(value.shape) != ((rank, 5120) if match[2] == 'a' else (1280, rank)):
            raise ValueError(f'Adapter tensor shape mismatch: {name}')
    if len(locations) != 8 or sum(t.numel() for t in final['adapter'].values()) != 25600 * rank:
        raise ValueError('Wrong insertion locations or parameter budget')
    adapter_hash = state_sha(final['adapter'])
    if not final['complete'] or final['step'] != len(batches) or final['samples_consumed'] != len(ledger):
        raise ValueError('Final checkpoint has not consumed the complete ledger')
    if final['consumed_ledger_sha256'] != digest.hexdigest() or final['adapter_sha256'] != adapter_hash:
        raise ValueError('Final consumed ledger or adapter hash mismatch')
    weight_sum = sum(float(entry['weight']) for entry in ledger)
    if not math.isclose(final['sum_weights_consumed'], weight_sum, rel_tol=1e-10, abs_tol=1e-7):
        raise ValueError('Sample weights consumed differ from ledger')
    if latest['identity'] != identity or latest['step'] != final['step'] or state_sha(latest['adapter']) != adapter_hash:
        raise ValueError('Latest and final checkpoint identities differ')
    if effective['frozen_sha256'] != final['frozen_sha256']:
        raise ValueError('Final backbone witness differs from initial backbone')
    world = int(final['world_size'])
    if status['world_size'] != world or status['step'] != len(batches) or status['samples_consumed'] != len(ledger):
        raise ValueError('Terminal status differs from actual checkpoint')
    witnesses = []
    for index in range(world):
        record = json.loads((run / f'final_rank{index}.json').read_text())
        if (record['world_size'] != world or record['samples_consumed'] != len(ledger)
                or record['adapter_sha256'] != adapter_hash or record['frozen_sha256'] != final['frozen_sha256']
                or record['single_dit_call'] is not True):
            raise ValueError(f'Final replica {index} witness differs')
        witnesses.append(record)
    if len(final['optimizer']['state']) != 8:
        raise ValueError('Optimizer state missing adapter factors')
    for state in final['optimizer']['state'].values():
        if int(state['step']) != len(batches) or not torch.isfinite(state['exp_avg']).all() or not torch.isfinite(state['exp_avg_sq']).all():
            raise ValueError('Optimizer is incomplete or nonfinite')
    events = read_jsonl(run / 'train.jsonl')
    by_step = {event['step']: event for event in events}
    if set(by_step) != set(range(1, len(batches) + 1)):
        raise ValueError('Missing training update evidence')
    for update, (first, last, epoch, at_end) in enumerate(batches, 1):
        event = by_step[update]
        if event['samples_consumed'] != last or event['actual_batch_size'] != last - first or event['pass'] != epoch or event['pass_end'] != at_end:
            raise ValueError(f'Update {update} differs from expected exact ledger schedule')
        if not all(math.isfinite(event[key]) for key in ('loss', 'mse', 'clamped_lpips', 'grad_norm')):
            raise ValueError('Nonfinite training trajectory')
    validation = read_jsonl(run / 'validation.jsonl')
    val_rows = read_jsonl(val_manifest)
    expected_val = set()
    for scene in sorted({r['scene'] for r in val_rows}):
        members = [r for r in val_rows if r['scene'] == scene]
        count = min(len(members), cfg.get('validation_per_scene', 16))
        expected_val.update(members[(j * len(members)) // count]['pair_id'] for j in range(count))
    pass_evidence = []
    for epoch, (steps, samples) in sorted(pass_ends.items()):
        path = run / f'pass_{epoch:03d}.pt'
        snapshot = torch.load(path, map_location='cpu', weights_only=False)
        for field in identity:
            if field != 'ledger_sha256' and snapshot['identity'][field] != identity[field]:
                raise ValueError(f'Pass {epoch} has a different shared identity')
        if (snapshot['pass'] != epoch or not snapshot['pass_end'] or snapshot['step'] != steps
                or snapshot['samples_consumed'] != samples or snapshot['consumed_ledger_sha256'] != prefix_hashes[samples]
                or snapshot['frozen_sha256'] != final['frozen_sha256']):
            raise ValueError(f'Pass {epoch} checkpoint does not match ledger boundary')
        if state_sha(snapshot['adapter']) != snapshot['adapter_sha256']:
            raise ValueError(f'Pass {epoch} adapter hash mismatch')
        observed = [v for v in validation if v['step'] == steps and v['pass_end'] and v['pass'] == epoch]
        if not observed:
            raise ValueError(f'Missing pass {epoch} validation')
        observed = observed[-1]
        ids = [r['pair_id'] for r in observed['pairs']]
        if len(ids) != len(set(ids)) or set(ids) != expected_val or not all(math.isfinite(r['lpips']) for r in observed['pairs']):
            raise ValueError(f'Pass {epoch} validation coverage or metrics are invalid')
        per_scene = defaultdict(list)
        for record in observed['pairs']:
            per_scene[record['scene']].append(record['lpips'])
        recomputed = {key: sum(value) / len(value) for key, value in per_scene.items()}
        mean = sum(recomputed.values()) / len(recomputed)
        if observed['scene_lpips'] != recomputed or not math.isclose(mean, observed['mean'], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Validation summary does not reproduce its per-image records')
        pass_evidence.append({'pass': epoch, 'samples': samples, 'steps': steps,
                              'checkpoint_sha256': sha(path), 'validation_lpips': mean})
    receipt = {'status': 'passed', 'run': args.run, 'engineering_only': identity['engineering'],
               'final_checkpoint_sha256': sha(run / 'final.pt'), 'identity': identity,
               'samples': len(ledger), 'sample_weight_sum': weight_sum, 'updates': len(batches),
               'passes': pass_evidence, 'final_world_size': world, 'adapter_sha256': adapter_hash,
               'frozen_sha256': final['frozen_sha256'], 'rank_witnesses': len(witnesses),
               'replayed_logged_updates': len(events) - len(by_step),
               'logical_ledger_exact': True, 'optimizer_complete': True,
               'validation_coverage_verified': True, 'scope': 'training provenance and accounting, not quality superiority'}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps({'status': 'passed', 'run': args.run, 'samples': len(ledger), 'updates': len(batches), 'output': str(output)}))


if __name__ == '__main__':
    main()
