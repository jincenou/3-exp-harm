"""Resumable metric-complete scan. Image retention is intentionally sparse."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch
from engine import (ROOT, GRID, Runner, numerical_identity, sha, digest, save_json,
                    load_image, shared_regions, scores, rgb_bytes, save_rgb)


def record_path(row, version):
    token = hashlib.sha256(row['key'].encode()).hexdigest()[:24]
    return ROOT / 'runs' / row['experiment'] / row['split'] / 'rows' / f'{token}_{version}.json'


def read_manifest(path, split=None):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    assert len({r['key'] for r in rows}) == len(rows)
    if split:
        rows = [r for r in rows if r['split'] == split]
    # Spread scenes throughout each shard, rather than finishing one long sequence first.
    rows.sort(key=lambda r: hashlib.sha256(r['key'].encode()).hexdigest())
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--split')
    p.add_argument('--taus', nargs='+', type=int, default=GRID)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=1)
    p.add_argument('--limit', type=int)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--require-selection')
    a = p.parse_args()
    assert 0 <= a.shard_index < a.shard_count
    assert len(set(a.taus)) == len(a.taus) and all(0 < t < 1000 for t in a.taus)
    if not a.smoke:
        smoke = json.loads((ROOT / 'audit/smoke.json').read_text())
        assert smoke['status'] == 'passed'
        assert smoke['numerical_identity'] == numerical_identity()
        if a.require_selection:
            sel = json.loads(Path(a.require_selection).read_text())
            assert sel, 'Missing locked development selection'
    manifest = Path(a.manifest).resolve()
    manifest_sha = sha(manifest)
    identity = numerical_identity()
    identity_sha = digest(identity)
    rows = read_manifest(manifest, a.split)
    # Save a small, fixed sample before looking at any metric, plus explicitly requested visuals.
    save_keys = {r['key'] for r in rows[:6]}
    extra = ROOT / 'audit/visual_keys.json'
    if extra.exists():
        save_keys |= set(json.loads(extra.read_text()))
    rows = rows[a.shard_index::a.shard_count]
    if a.limit:
        rows = rows[:a.limit]
    lock_key = digest(dict(manifest=str(manifest), split=a.split, shard=a.shard_index,
                           count=a.shard_count))[:24]
    lock_path = ROOT / 'runs/locks' / f'{lock_key}.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = []
    for row in rows:
        for version, source in row['versions'].items():
            path = record_path(row, version)
            saved = json.loads(path.read_text()) if path.exists() else None
            if saved:
                assert saved['identity_sha256'] == identity_sha, f'Stale code/weights {path}'
                assert saved['manifest_sha256'] == manifest_sha, f'Changed manifest {path}'
                assert saved['key'] == row['key'] and saved['version'] == version
                assert saved['source']['input_sha256'] == source['input_sha256']
                assert saved['source']['gt_sha256'] == source['gt_sha256']
                assert len({c['tau'] for c in saved['candidates']}) == len(saved['candidates'])
                for c in saved['candidates']:
                    assert c['dit_calls'] == 1
                    if c.get('image_path'):
                        assert sha(c['image_path']) == c['image_sha256']
            present = {c['tau'] for c in saved['candidates']} if saved else set()
            missing = [t for t in a.taus if t not in present]
            if missing:
                pending.append((row, version, source, path, saved, missing))
    print(json.dumps(dict(event='pending',records=len(rows),version_records=len(pending),
                          predictions=sum(len(item[-1]) for item in pending),manifest_sha256=manifest_sha)),flush=True)
    if not pending:
        return
    runner = Runner()
    started = time.time()
    completed_predictions = 0
    region_cache = {}
    with torch.inference_mode():
        warm = load_image(pending[0][2]['input'])[None, :, None].cuda().to(torch.bfloat16)
        for _ in range(2):
            runner.predict(warm, 250)
        del warm
        for index, (row, version, source, path, saved, missing) in enumerate(pending):
            if index % 10 == 0:
                assert shutil.disk_usage(ROOT).free > 10 * 1024**3, 'Disk reserve below 10 GiB'
            for role in ('input', 'gt'):
                assert sha(source[role]) == source[role + '_sha256'], (row['key'], role)
            if row['key'] not in region_cache:
                region_cache = {row['key']: shared_regions(row)}
            regions = region_cache[row['key']]
            inp = load_image(source['input'])[None].cuda()
            gt = load_image(source['gt'])[None].cuda()
            tensor = inp[:, :, None].to(torch.bfloat16)
            if saved is None:
                saved = {k: row.get(k) for k in ('key', 'experiment', 'scene', 'log_token', 'split',
                         'exposure_token', 'camera', 'edited', 'timestamp_us', 'edit_mode',
                         'known_semantic_issue', 'prior_semantic_exclusion', 'log_overlap',
                         'log_independent_of_main34', 'overlap_old_test_exposure')}
                saved.update(schema_version=1,version=version,manifest_sha256=manifest_sha,
                             identity_sha256=identity_sha,identity=identity,
                             source={k:source[k] for k in ('input','gt','input_sha256','gt_sha256')},
                             input_metrics=scores(inp,gt,runner,regions),regions=regions,candidates=[])
            else:
                assert saved['regions'] == regions
            for tau in missing:
                pred, event = runner.predict(tensor, tau)
                result = dict(event, **scores(pred, gt, runner, regions))
                rgb = rgb_bytes(pred)
                result['prediction_rgb_sha256'] = hashlib.sha256(rgb.tobytes()).hexdigest()
                if row['key'] in save_keys:
                    image_path = path.parent.parent / 'images' / f'{path.stem}_tau{tau}.png'
                    save_rgb(rgb,image_path)
                    result.update(image_path=str(image_path),image_sha256=sha(image_path))
                saved['candidates'].append(result)
                saved['candidates'].sort(key=lambda c:c['tau'])
                save_json(path,saved)
                completed_predictions += 1
                del pred
            del inp,gt,tensor
            if (index+1)%10==0 or index+1==len(pending):
                state=dict(event='progress',manifest=manifest.name,split=a.split,shard=a.shard_index,
                           shard_count=a.shard_count,done=index+1,total=len(pending),
                           predictions=completed_predictions,seconds=time.time()-started,
                           gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),time=time.time())
                save_json(ROOT/'runs/progress'/f'{lock_key}.json',state)
                print(json.dumps(state),flush=True)
    save_json(ROOT/'runs/completed'/f'{lock_key}_{digest(a.taus)[:10]}.json',
              dict(status='complete',manifest_sha256=manifest_sha,identity_sha256=identity_sha,
                   records=len(rows),taus=a.taus,predictions_new=completed_predictions,
                   seconds=time.time()-started))


if __name__=='__main__':
    main()
