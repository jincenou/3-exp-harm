"""Register metadata-selected engineering images before reading model scores."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_scene')


def write_rows(path, rows):
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def main():
    splits = {split: [json.loads(line) for line in (ROOT / 'data' / f'{split}.jsonl').read_text().splitlines()]
              for split in ('train', 'val')}
    train = sorted(splits['train'], key=lambda r: r['pair_id'])
    predicates = [('unedited_empty_roi', lambda r: not r['edited'] and not r['asset_visible']),
                  ('edited_empty_roi', lambda r: r['edited'] and not r['asset_visible']),
                  ('night_visible_asset', lambda r: r['scene'] == 'scene-1081' and r['asset_visible']),
                  ('day_visible_asset', lambda r: r['scene'] != 'scene-1081' and r['asset_visible'])]
    engineering = []
    for reason, predicate in predicates:
        matches = [row for row in train if predicate(row)]
        if not matches:
            raise ValueError(f'No engineering input satisfying {reason}')
        engineering.append(dict(matches[0], engineering_reason=reason))
    if len({r['pair_id'] for r in engineering}) != 4:
        raise ValueError('Engineering witnesses must be distinct')
    write_rows(ROOT / 'data/eval_engineering.jsonl', engineering)
    witnesses = []
    for split, rows in splits.items():
        logs = defaultdict(list)
        for row in rows:
            logs[row['log']].append(row)
        queues = {key: sorted(value, key=lambda r: hashlib.sha256(('route-witness-712:' + r['pair_id']).encode()).hexdigest())
                  for key, value in sorted(logs.items())}
        chosen = []
        cursor = 0
        while len(chosen) < 32:
            for log, queue in queues.items():
                if cursor < len(queue) and len(chosen) < 32:
                    chosen.append(dict(queue[cursor], engineering_split=split))
            cursor += 1
        witnesses.extend(chosen)
    path = ROOT / 'data/route_witness.jsonl'
    write_rows(path, witnesses)
    receipt = {'selection_scope': 'train and validation only; no model scores or group assignments used',
               'eval_cases': {r['engineering_reason']: r['pair_id'] for r in engineering},
               'route_witness_count': len(witnesses), 'route_split_counts': {'train': 32, 'val': 32},
               'route_manifest_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (ROOT / 'audit/evaluation_witness.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
