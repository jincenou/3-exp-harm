"""Freeze deterministic sample ledgers; keep all pairs and equal exposure mass."""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_scene')


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/train.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--passes', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--assignments', type=Path)
    parser.add_argument('--group', type=int)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    indexed = {row['pair_id']: row for row in rows}
    if len(indexed) != len(rows) or args.passes < 1:
        raise ValueError('Manifest IDs must be unique; passes must be positive')
    exposures = collections.Counter(row['exposure_key'] for row in rows)
    norm = len(rows) / len(exposures)
    groups = None
    if args.assignments:
        assigned = [json.loads(line) for line in args.assignments.read_text().splitlines()]
        groups = {row['pair_id']: int(row['group']) for row in assigned}
        if not set(indexed).issubset(groups):
            raise ValueError('Group assignment missing training IDs')
    if args.group is not None and groups is None:
        raise ValueError('An expert ledger requires assignments')
    entries = []
    global_position = 0
    for epoch in range(args.passes):
        identifiers = sorted(indexed)
        random.Random(args.seed + epoch).shuffle(identifiers)
        for identifier in identifiers:
            row = indexed[identifier]
            group = groups[identifier] if groups else None
            if args.group is None or group == args.group:
                entries.append(dict(pair_id=identifier, weight=norm / exposures[row['exposure_key']],
                                    exposure_weight=norm / exposures[row['exposure_key']],
                                    epoch=epoch, position=len(entries), global_position=global_position,
                                    group=group))
            global_position += 1
    if not entries:
        raise ValueError('Empty training ledger')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in entries)
    if args.output.exists() and args.output.read_text() != payload:
        raise FileExistsError('Refusing to change an existing sample ledger')
    args.output.write_text(payload)
    weights = collections.defaultdict(float)
    for entry in entries:
        weights[indexed[entry['pair_id']]['exposure_key']] += entry['weight']
    epoch_counts = collections.Counter(entry['epoch'] for entry in entries)
    receipt = dict(manifest=str(args.manifest), manifest_sha256=sha(args.manifest),
                   ledger=str(args.output), ledger_sha256=sha(args.output), passes=args.passes,
                   seed=args.seed, group=args.group, samples=len(entries), global_samples=global_position,
                   unique_pairs=len({entry['pair_id'] for entry in entries}),
                   unique_exposures=len(weights), weight_sum=sum(weights.values()),
                   weight_normalization='N_all_train_pairs/N_all_train_exposures divided by variants per exposure',
                   normalization=norm, assignments_sha256=sha(args.assignments) if args.assignments else None,
                   optimizer_updates=sum((count + 7) // 8 for count in epoch_counts.values()),
                   epoch_samples=dict(epoch_counts),
                   epoch_last_batches={epoch: count % 8 or 8 for epoch, count in epoch_counts.items()})
    if args.group is None:
        expected_mass = norm * args.passes
        if max(abs(weight - expected_mass) for weight in weights.values()) > 1e-8:
            raise AssertionError('Different total mass across physical exposures')
        if abs(receipt['weight_sum'] - len(entries)) > 1e-7:
            raise AssertionError('Training weights must have mean one')
    write_json(args.output.with_suffix('.receipt.json'), receipt)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
