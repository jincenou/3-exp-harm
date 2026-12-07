"""Append only tau=400 in a new experiment, reusing frozen legacy metrics/ROIs.

Host --dry-run uses only the Python standard library. GPU inference imports the
unchanged quality-shift Runner lazily. No legacy result or source is modified.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time


ROOT = Path('/mnt/ojc/workplace2/dh_scene_tau')
LEGACY = Path('/mnt/ojc/workplace2/dh_quality_shift')
BASE = Path('/mnt/ojc/workplace2/dh_tau')
WEIGHTS = Path('/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl')
GRID = [100, 175, 250, 350, 400]
TAU = 400
EXPECTED_OLD_IDENTITY = '28f9216afecb0853f7a5960f1fec12a0bfd6fbffe05716376ca5d60ddeafe4b3'
MANIFESTS = {name: LEGACY / 'manifests' / filename for name, filename in (
    ('A', 'A_all.jsonl'), ('B', 'B_visible.jsonl'), ('next50', 'next50_all.jsonl'))}
METRICS = ('lpips', 'psnr', 'ssim')
_file_hash_cache = {}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(value):
    # Identical serialization to the legacy core.digest.
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_stamp(path):
    p = Path(path)
    s = p.stat()
    return dict(path=str(p.resolve()), size=s.st_size, mtime_ns=s.st_mtime_ns,
                ctime_ns=s.st_ctime_ns, device=s.st_dev, inode=s.st_ino)


def sha(path):
    stamp = file_stamp(path)
    key = tuple(stamp.items())
    if key not in _file_hash_cache:
        with Path(path).open('rb') as stream:
            _file_hash_cache[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(file_stamp(path) == stamp, f'File changed while hashing: {path}')
    return _file_hash_cache[key]


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


@contextlib.contextmanager
def lock_file(path, blocking=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def record_path(root, row, version):
    token = hashlib.sha256(row['key'].encode()).hexdigest()[:24]
    return root / row['experiment'] / row['split'] / 'rows' / f'{token}_{version}.json'


def legacy_identity():
    p = read_json(BASE / 'audit/protocol.json')
    result = dict(
        old_protocol_sha256=sha(BASE / 'audit/protocol.json'),
        core_sha256=sha(BASE / 'code/core.py'),
        wrapper_sha256=sha(BASE / 'code/pix2pix_turbo_harmonizer.py'),
        weights_sha256=p['weights_sha256'],
        engine_sha256=sha(LEGACY / 'code/engine.py'),
        worker_sha256=sha(LEGACY / 'code/worker.py'), history=0, batch=1,
        statistical_plan_sha256=sha(LEGACY / 'audit/statistical_plan.json'),
        preprocessing=p['preprocessing'], metric=p['metric'])
    require(result['core_sha256'] == p['metric_source_sha256'], 'Legacy metric code changed')
    require(result['wrapper_sha256'] == p['wrapper_sha256'], 'Legacy wrapper changed')
    require(digest(result) == EXPECTED_OLD_IDENTITY, 'Legacy numerical identity changed')
    smoke = read_json(LEGACY / 'audit/smoke.json')
    require(smoke['status'] == 'passed' and smoke['numerical_identity'] == result,
            'Legacy numerical smoke no longer matches')
    return result


def verify_metrics(values, regions):
    for prefix, present in (('', True), ('background_', bool(regions['background_box'])),
                            ('asset_', bool(regions['asset_box']))):
        for name in METRICS:
            value = values[prefix + name]
            require((isinstance(value, (float, int)) and math.isfinite(value)) if present else value is None,
                    f'Invalid {prefix + name}: {value}')


def verify_regions(regions, experiment):
    for name in ('background_box', 'asset_box'):
        box = regions[name]
        if box is not None:
            require(isinstance(box, list) and len(box) == 4 and
                    all(type(v) is int for v in box), f'Invalid {name}')
            x0, y0, x1, y1 = box
            require(0 <= x0 < x1 <= 1024 and 0 <= y0 < y1 <= 576, f'Invalid {name}: {box}')
            require(x1 - x0 >= 64 and y1 - y0 >= 64, f'LPIPS crop too small: {box}')
    if experiment == 'A':
        require(regions['background_box'] is None and regions['asset_box'] is None,
                'A must retain legacy full-image-only evaluation')


def read_old(row, version, manifest_sha, expected_identity, frozen):
    path = record_path(LEGACY / 'runs', row, version)
    raw = path.read_bytes()
    record_sha = hashlib.sha256(raw).hexdigest()
    old = json.loads(raw)
    require(frozen['source_record'] == str(path) and frozen['source_record_sha256'] == record_sha,
            f'Old record differs from frozen source index: {path}')
    require(frozen['manifest_sha256'] == manifest_sha, f'Frozen manifest differs: {path}')
    require(old['identity'] == expected_identity and
            old['identity_sha256'] == digest(old['identity']), f'Invalid old identity: {path}')
    require(old['manifest_sha256'] == manifest_sha, f'Old manifest differs: {path}')
    for name in ('key', 'experiment', 'scene', 'log_token', 'split', 'camera', 'exposure_token'):
        require(old[name] == row[name], f'Old row mismatch {name}: {path}')
    require(old['version'] == version, f'Old version mismatch: {path}')
    source = {k: row['versions'][version][k] for k in ('input', 'gt', 'input_sha256', 'gt_sha256')}
    require(old['source'] == source, f'Old source differs: {path}')
    require(all(frozen[role + '_sha256'] == source[role + '_sha256'] for role in ('input', 'gt')),
            f'Frozen input/GT identity differs: {path}')
    # Cache actual source hashes per process, including repeated GT paths.
    for role in ('input', 'gt'):
        require(sha(source[role]) == source[role + '_sha256'], f'Changed {role}: {source[role]}')
    verify_regions(old['regions'], row['experiment'])
    verify_metrics(old['input_metrics'], old['regions'])
    candidates = {c['tau']: c for c in old['candidates']}
    require(len(candidates) == len(old['candidates']) and set(GRID[:-1]) <= set(candidates),
            f'Missing/duplicate legacy candidates: {path}')
    for tau in GRID[:-1]:
        require(candidates[tau]['dit_calls'] == 1, f'Invalid old DiT count: {path}')
        verify_metrics(candidates[tau], old['regions'])
    return dict(row=row, version=version, old=old, old_path=path, old_sha=record_sha)


def verify_saved(path, item, identity, manifest_sha, needs_image):
    if not path.exists():
        return None
    saved = read_json(path)
    require(saved['content_sha256'] == digest({k: v for k, v in saved.items() if k != 'content_sha256'}),
            f'Output content digest differs: {path}')
    old = item['old']
    require(saved['identity'] == identity and saved['identity_sha256'] == digest(identity),
            f'New numerical identity changed: {path}')
    require(saved['manifest_sha256'] == manifest_sha and saved['protocol_sha256'] == identity['protocol_sha256'],
            f'New protocol/manifest changed: {path}')
    require(saved['key'] == old['key'] and saved['version'] == item['version'], f'Wrong output row: {path}')
    require(saved['source_record_sha256'] == item['old_sha'] and
            saved['source_record_path'] == str(item['old_path']) and
            saved['source_identity'] == old['identity'] and
            saved['source_identity_sha256'] == old['identity_sha256'], f'Legacy provenance changed: {path}')
    require(saved['source'] == old['source'] and saved['regions'] == old['regions'] and
            saved['input_metrics'] == old['input_metrics'], f'Reused data/regions differ: {path}')
    require(saved['regions_sha256'] == digest(old['regions']), f'Region digest differs: {path}')
    candidates = saved['candidates']
    require(len(candidates) == 1 and candidates[0]['tau'] == TAU, f'Only tau400 allowed: {path}')
    candidate = candidates[0]
    require(candidate['dit_calls'] == 1 and candidate['latent_shape'] == [1, 16, 1, 72, 128],
            f'Incorrect inference shape/count: {path}')
    require(candidate.get('actual_sigma') and candidate.get('actual_dit_time') and
            len(candidate['prediction_rgb_sha256']) == 64, f'Incomplete numerical receipt: {path}')
    verify_metrics(candidate, old['regions'])
    if candidate.get('image_path'):
        require(sha(candidate['image_path']) == candidate['image_sha256'], f'Saved PNG changed: {path}')
    require(not needs_image or candidate.get('image_path'),
            f'Existing result lacks newly requested image; retain original visual selection: {path}')
    return saved


def verify_weights(output_root, expected):
    # One full weight read across concurrent workers; later workers check the
    # hash receipt plus filesystem identity, size, mtime and ctime.
    with lock_file(output_root / 'locks/weights.lock', blocking=True):
        receipt_path = output_root / 'provenance/weights.json'
        stamp = file_stamp(WEIGHTS)
        receipt = read_json(receipt_path) if receipt_path.exists() else None
        if not receipt or receipt.get('stamp') != stamp or receipt.get('sha256') != expected:
            actual = sha(WEIGHTS)
            require(actual == expected, 'Frozen model weights changed')
            receipt = dict(stamp=stamp, sha256=actual, checked_at=time.time(), method='full_sha256')
            save_json(receipt_path, receipt)
        return receipt


def make_record(item, identity, manifest_sha, candidate):
    old = item['old']
    result = {k: old.get(k) for k in (
        'key', 'experiment', 'scene', 'log_token', 'split', 'exposure_token', 'camera',
        'edited', 'timestamp_us', 'edit_mode', 'known_semantic_issue', 'prior_semantic_exclusion',
        'log_overlap', 'log_independent_of_main34', 'overlap_old_test_exposure')}
    result.update(schema_version=2, version=item['version'], manifest_sha256=manifest_sha,
                  protocol_sha256=identity['protocol_sha256'], identity=identity,
                  identity_sha256=digest(identity), source_record_path=str(item['old_path']),
                  source_record_sha256=item['old_sha'], source_identity=old['identity'],
                  source_identity_sha256=old['identity_sha256'], source=old['source'],
                  input_metrics=old['input_metrics'], input_metrics_reused=True,
                  regions=old['regions'], regions_sha256=digest(old['regions']),
                  region_policy='exact_legacy_coordinates_no_mask_recomputation', candidates=[candidate])
    return result


def run(a):
    require(0 <= a.shard_index < a.shard_count, 'Invalid shard')
    require(a.limit is None or a.limit >= 0, 'Negative limit')
    output_root = Path(a.output_root).resolve()
    require(output_root.is_relative_to((ROOT / 'runs').resolve()), 'Output must be inside new experiment runs/')
    require(not a.smoke or (a.limit is not None and 0 < a.limit <= 8 and output_root != ROOT / 'runs'),
            'Smoke requires 1..8 rows and a separate --output-root under runs/')
    require(not a.verify_replay_tau or a.smoke, 'Replay250 is allowed only with --smoke')
    protocol_path = ROOT / 'audit/protocol.json'
    protocol = read_json(protocol_path)
    require(protocol['grid'] == GRID, 'Protocol candidate grid differs')
    require(protocol['new_grid'] == [TAU] and protocol['reused_grid'] == GRID[:-1], 'Protocol reuse grid differs')
    require(protocol['history'] == 0 and protocol['batch'] == 1 and protocol['training'] is False and
            protocol['dit_calls_per_prediction'] == 1, 'Protocol inference settings differ')
    protocol_sha = sha(protocol_path)
    old_identity = legacy_identity()
    require(protocol['old_identity_sha256'] == digest(old_identity) and
            protocol['base_model_sha256'] == old_identity['weights_sha256'], 'Protocol model identity differs')
    source_index_path = ROOT / 'audit/source_records.jsonl'
    source_index = {}
    for line in source_index_path.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            key = (entry['key'], entry['version'])
            require(key not in source_index, 'Duplicate frozen source entry')
            source_index[key] = entry
    identity = dict(protocol_sha256=protocol_sha, worker_sha256=sha(__file__),
                    source_records_sha256=sha(source_index_path),
                    source_numerical_identity_sha256=digest(old_identity),
                    engine_sha256=old_identity['engine_sha256'], core_sha256=old_identity['core_sha256'],
                    wrapper_sha256=old_identity['wrapper_sha256'], weights_sha256=old_identity['weights_sha256'],
                    preprocessing=old_identity['preprocessing'], metric=old_identity['metric'],
                    history=0, batch=1, inference_taus=[TAU], reuse_taus=GRID[:-1],
                    region_policy='exact_legacy_coordinates_no_mask_recomputation')
    if not a.smoke and not a.dry_run:
        smoke = read_json(ROOT / 'audit/smoke.json')
        require(smoke['status'] == 'passed' and smoke['protocol_sha256'] == protocol_sha,
                'New smoke not passed for the locked protocol')
        if 'worker_sha256' in smoke:
            require(smoke['worker_sha256'] == identity['worker_sha256'], 'Worker changed since smoke')
    manifest = Path(a.manifest).resolve()
    require(manifest in {p.resolve() for p in MANIFESTS.values()}, 'Use the three original, unmodified manifests')
    manifest_sha = sha(manifest)
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    require(len({row['key'] for row in rows}) == len(rows), 'Duplicate manifest keys')
    require(all(MANIFESTS[row['experiment']].resolve() == manifest for row in rows), 'Mixed manifest experiment')
    require(all(protocol['sources'][row['experiment']]['sha256'] == manifest_sha and
                Path(protocol['sources'][row['experiment']]['path']).resolve() == manifest for row in rows),
            'Manifest differs from explicit protocol source lock')
    if a.split:
        rows = [row for row in rows if row['split'] == a.split]
    rows.sort(key=lambda row: hashlib.sha256(row['key'].encode()).hexdigest())
    save_keys = set()
    visual_sha = None
    if a.save_selected:
        visual_sha = sha(a.save_selected)
        value = read_json(a.save_selected)
        keys = value['keys'] if isinstance(value, dict) else value
        require(isinstance(keys, list) and all(isinstance(key, str) for key in keys), 'Visual selection must list keys')
        save_keys = set(keys)
    rows = rows[a.shard_index::a.shard_count]
    if a.limit is not None:
        rows = rows[:a.limit]
    shard_key = digest(dict(manifest=str(manifest), split=a.split, shard=a.shard_index,
                            count=a.shard_count))[:24]
    with lock_file(output_root / 'locks' / f'{shard_key}.lock'):
        pending = []
        total_versions = 0
        for row in rows:
            shared = None
            for version in row['versions']:
                total_versions += 1
                item = read_old(row, version, manifest_sha, old_identity, source_index[(row['key'], version)])
                if shared is not None:
                    require(item['old']['regions'] == shared, f'Versions have unequal common regions: {row["key"]}')
                shared = item['old']['regions']
                path = record_path(output_root, row, version)
                item.update(path=path, needs_image=row['key'] in save_keys)
                if verify_saved(path, item, identity, manifest_sha, item['needs_image']) is None:
                    pending.append(item)
        state = dict(event='pending', manifest=str(manifest), manifest_sha256=manifest_sha,
                     protocol_sha256=protocol_sha, identity_sha256=digest(identity),
                     shard=a.shard_index, shard_count=a.shard_count, rows=len(rows),
                     total_version_records=total_versions, pending=len(pending), tau=TAU,
                     reused_taus=GRID[:-1], dry_run=a.dry_run, source_files_sha256_verified=True)
        print(json.dumps(state), flush=True)
        if a.dry_run:
            return
        if not pending:
            save_json(output_root / 'completed' / f'{shard_key}.json',
                      dict(state, status='complete', predictions_new=0, seconds=0))
            return
        verify_weights(output_root, old_identity['weights_sha256'])
        sys.path.insert(0, str(LEGACY / 'code'))
        sys.path.insert(1, str(BASE / 'code'))
        import torch
        import engine
        require(Path(engine.__file__).resolve() == (LEGACY / 'code/engine.py').resolve(), 'Wrong Runner import')
        require(engine.numerical_identity() == old_identity, 'Imported numerical identity differs')
        runner = engine.Runner()
        started = time.time()
        completed = 0
        gt_key, gt = None, None
        with torch.inference_mode():
            for index, item in enumerate(pending):
                row, old, path = item['row'], item['old'], item['path']
                if index % 10 == 0:
                    require(shutil.disk_usage(ROOT).free > 10 * 1024**3, 'Disk reserve below 10 GiB')
                    require(sha(protocol_path) == protocol_sha, 'Protocol changed during run')
                # Also protects overlapping launches with different shard counts.
                record_lock = output_root / 'locks/records' / f'{row["experiment"]}_{row["split"]}_{path.stem}.lock'
                with lock_file(record_lock, blocking=True):
                    require(sha(item['old_path']) == item['old_sha'], 'Old record changed during run')
                    if verify_saved(path, item, identity, manifest_sha, item['needs_image']) is not None:
                        continue
                    source = old['source']
                    for role in ('input', 'gt'):
                        require(sha(source[role]) == source[role + '_sha256'], f'Source changed: {source[role]}')
                    inp = engine.load_image(source['input'])[None].cuda()
                    if gt_key != source['gt_sha256']:
                        gt = engine.load_image(source['gt'])[None].cuda()
                        gt_key = source['gt_sha256']
                    tensor = inp[:, :, None].to(torch.bfloat16)
                    if a.verify_replay_tau and index == 0:
                        replay, event = runner.predict(tensor, a.verify_replay_tau)
                        replay_scores = engine.scores(replay, gt, runner, old['regions'])
                        rgb_hash = hashlib.sha256(engine.rgb_bytes(replay).tobytes()).hexdigest()
                        prior = next(c for c in old['candidates'] if c['tau'] == a.verify_replay_tau)
                        deltas = {k: abs(v - prior[k]) for k, v in replay_scores.items() if v is not None}
                        passed = rgb_hash == prior['prediction_rgb_sha256'] and max(deltas.values()) <= 1e-5
                        receipt = dict(status='passed' if passed else 'failed', key=row['key'], version=item['version'],
                                       tau=a.verify_replay_tau, event=event, metric_absolute_deltas=deltas,
                                       metric_atol=1e-5, prediction_rgb_sha256=rgb_hash,
                                       old_prediction_rgb_sha256=prior['prediction_rgb_sha256'],
                                       source_record_sha256=item['old_sha'], identity=identity,
                                       protocol_sha256=protocol_sha, entered_formal_candidates=False)
                        save_json(output_root / 'provenance' / f'replay_{shard_key}.json', receipt)
                        require(passed, 'Replay250 differs from frozen legacy result; inspect replay receipt')
                        del replay
                    pred, event = runner.predict(tensor, TAU)
                    candidate = dict(event, **engine.scores(pred, gt, runner, old['regions']))
                    verify_metrics(candidate, old['regions'])
                    rgb = engine.rgb_bytes(pred)
                    candidate['prediction_rgb_sha256'] = hashlib.sha256(rgb.tobytes()).hexdigest()
                    if item['needs_image']:
                        image_path = path.parent.parent / 'images' / f'{path.stem}_tau{TAU}.png'
                        engine.save_rgb(rgb, image_path)
                        candidate.update(image_path=str(image_path), image_sha256=sha(image_path))
                    saved = make_record(item, identity, manifest_sha, candidate)
                    saved['visual_selection_sha256'] = visual_sha
                    saved['content_sha256'] = digest(saved)
                    save_json(path, saved)
                    completed += 1
                    del inp, tensor, pred, rgb
                if (index + 1) % 10 == 0 or index + 1 == len(pending):
                    progress = dict(state, event='progress', done=index + 1, total=len(pending),
                                    predictions_new=completed, seconds=time.time() - started,
                                    gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), time=time.time())
                    save_json(output_root / 'progress' / f'{shard_key}.json', progress)
                    print(json.dumps(progress), flush=True)
        save_json(output_root / 'completed' / f'{shard_key}.json',
                  dict(state, status='complete', predictions_new=completed, seconds=time.time() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--split')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--save-selected', help='JSON list of keys or object containing keys; no metric-based selection')
    parser.add_argument('--output-root', default=str(ROOT / 'runs'))
    parser.add_argument('--dry-run', action='store_true', help='Validate identities, real source hashes and resume state without torch')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--verify-replay-tau', type=int, choices=[250])
    run(parser.parse_args())


if __name__ == '__main__':
    main()
