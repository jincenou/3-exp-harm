"""Freeze scene-specialist manifests after read-only image and provenance checks."""
import argparse
import asyncio
import csv
import hashlib
import io
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

BASE = Path('/mnt/ojc/workplace2')
ROOT = BASE / 'dh_scene'
DATA = ROOT / 'data'
AUDIT = ROOT / 'audit'
VERSIONS = {'new': 'production_f9c0698a8bcf40db', 'next50': 'production_105302f8eeb46efd'}
EXTRA_VAL = {'bc41a49366734ebf978d6a71981537dc', 'd7fd2bb9696d43af901326664e42340b'}


def readl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def savel(path, rows, immutable=False):
    path = Path(path)
    text = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)
    if immutable and path.exists():
        assert path.read_text() == text, f'Frozen/preliminary manifest changed: {path}'
        return
    temporary = path.with_suffix('.jsonl.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def stat_rows(rows):
    return {'pairs': len(rows), 'exposures': len({r['exposure_key'] for r in rows}),
            'scenes': len({r['scene'] for r in rows}), 'logs': len({r['log'] for r in rows}),
            'edited': sum(r['edited'] for r in rows),
            'log_ids': sorted({r['log'] for r in rows}),
            'scene_ids': sorted({r['scene'] for r in rows})}


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    nusc = Path('/mnt/public_data/nuScenes/v1.0-trainval')
    scene_path = nusc / 'scene.json'
    scenes = {r['name']: r for r in json.loads(scene_path.read_text())}
    log_path = nusc / 'log.json'
    logs = {r['token']: r for r in json.loads(log_path.read_text())}
    labels_path = BASE / 'dh_scene_research/data/published_scene_labels.csv'
    labels = {r['scene']: r for r in csv.DictReader(labels_path.open(encoding='utf-8-sig'))}
    decisions_path = BASE / 'dh_moe/audit/semantic_decisions.json'
    decisions = json.loads(decisions_path.read_text())['excluded']
    old_exclusions_path = BASE / 'dh_moe/audit/exclusions.json'
    old_exclusions = {r['record']['exposure_id']: r['record'] for r in json.loads(old_exclusions_path.read_text())}
    sources = [scene_path, log_path, labels_path, decisions_path, old_exclusions_path]
    roles = {}
    for split in ('train', 'val', 'test'):
        source = BASE / f'dh_moe/audit/{split}.jsonl'
        sources.append(source)
        for row in readl(source):
            log = scenes[row['scene']]['log_token']
            assert log not in roles or roles[log] == split
            roles[log] = split
    assert not EXTRA_VAL.intersection(roles)
    roles.update({log: 'val' for log in EXTRA_VAL})
    raw, excluded, file_tasks = [], [], []
    release_receipts = {}
    for batch, version in VERSIONS.items():
        version_root = BASE / 'dataset' / batch / 'versions' / version
        assert (BASE / 'dataset' / batch / 'current').resolve() == version_root
        ep = version_root / 'metadata/exposures.jsonl'
        gp = version_root / 'metadata/groups.jsonl'
        sources.extend((ep, gp))
        rows, groups = readl(ep), readl(gp)
        group_by_id = defaultdict(list)
        view_by_id = {}
        for group in groups:
            assert group['supervision']['primary'] == 'gt'
            for view in group['views']:
                if view['exposure_id'] in view_by_id:
                    assert view == view_by_id[view['exposure_id']]
                view_by_id[view['exposure_id']] = view
                group_by_id[view['exposure_id']].append(group)
        assert set(group_by_id) == {r['exposure_id'] for r in rows}
        release_receipts[batch] = {'version': version, 'rows': len(rows), 'groups': len(groups)}
        for source in rows:
            associations = group_by_id[source['exposure_id']]
            group = associations[0]
            assert view_by_id[source['exposure_id']] == source
            assert all({k: v['kind'] for k, v in g['members'].items()} ==
                       {k: v['kind'] for k, v in group['members'].items()} for g in associations)
            scene = scenes[source['scene']]
            log = scene['log_token']
            label = labels[source['scene']]
            paths = {role: str(version_root / f['path']) for role, f in source['files'].items()}
            record = dict(source, id=source['exposure_id'], pair_id=source['exposure_id'],
                          release_split=source['split'], split=roles[log],
                          dataset=batch, source_version=version, source_root=str(version_root),
                          group_id=group['group_id'], group_audit=str(version_root / group['audit']),
                          group_audit_sha256=group['audit_sha256'],
                          group_ids=[g['group_id'] for g in associations],
                          log=log, log_token=log, paths=paths, **paths,
                          exposure_key=source['sample_data_token'],
                          location=logs[log]['location'], logfile=logs[log]['logfile'],
                          condition_label=label['candidate_group'], light_label=label['light_label'],
                          rain_label=label['rain_label'],
                          condition_evidence='Provisional scene representative-image light; explicit nuScenes rain metadata',
                          member_count=len(group['members']),
                          visible_multiobject_cameras=group['visibility']['multi_object_cameras'])
            raw.append(record)
            for role, description in source['files'].items():
                file_tasks.append({'path': paths[role], 'expected_sha256': description['sha256'],
                                   'role': role, 'pair_id': record['id'], 'edited': record['edited']})
            reasons = []
            rigid = len(group['members']) >= 2 and all(m['kind'] == 'rigid' for m in group['members'].values())
            if not rigid:
                reasons.append('non_rigid_multiobject_group')
            flagged = sorted(set(source['instance_tokens']).intersection(decisions))
            if flagged:
                old = old_exclusions[source['exposure_id']]
                assert all(source['files'][role]['sha256'] == old['files'][role]['sha256'] for role in ('input', 'gt'))
                reasons.append('previously_verified_semantic_mismatch')
            if reasons:
                excluded.append({'pair_id': record['id'], 'scene': record['scene'], 'log': log,
                                 'reasons': reasons, 'flagged_instances': flagged,
                                 'input_gt_hashes_match_prior': bool(flagged)})
    assert len(raw) == 19873 and len({r['id'] for r in raw}) == len(raw)
    assert Counter(reason for e in excluded for reason in e['reasons']) == {
        'non_rigid_multiobject_group': 42, 'previously_verified_semantic_mismatch': 1439}
    excluded_ids = {r['pair_id'] for r in excluded}
    selected = sorted((r for r in raw if r['id'] not in excluded_ids), key=lambda r: (r['log'], r['scene'], r['timestamp_us'], r['camera'], r['id']))
    assert len(selected) == 18392
    variants = Counter(r['exposure_key'] for r in selected)
    for row in selected:
        row['exposure_variants'] = variants[row['exposure_key']]
        row['exposure_weight'] = 1.0 / variants[row['exposure_key']]
    for key in ('log', 'scene', 'exposure_key'):
        memberships = defaultdict(set)
        for row in selected:
            memberships[row[key]].add(row['split'])
        assert all(len(v) == 1 for v in memberships.values()), key
    gt_hash_roles = defaultdict(set)
    physical_gt = defaultdict(set)
    for row in selected:
        gt_hash_roles[row['files']['gt']['sha256']].add(row['split'])
        physical_gt[row['exposure_key']].add(row['files']['gt']['sha256'])
    assert all(len(v) == 1 for v in gt_hash_roles.values())
    assert all(len(v) == 1 for v in physical_gt.values())
    savel(DATA / 'preliminary.jsonl', selected, immutable=True)
    savel(AUDIT / 'data_source_records.jsonl', raw, immutable=True)
    savel(AUDIT / 'data_file_tasks.jsonl', file_tasks, immutable=True)
    savel(DATA / 'exclusions.jsonl', excluded, immutable=True)
    splits = {}
    for split in ('train', 'val', 'test'):
        sub = [r for r in selected if r['split'] == split]
        savel(DATA / f'preliminary_{split}.jsonl', sub, immutable=True)
        splits[split] = stat_rows(sub)
    save(AUDIT / 'data_preparation.json', {
        'status': 'preliminary_awaiting_file_and_semantic_review',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'split_rule': 'Preserve dh_moe 16 train / 3 val / 4 test logs; assign both previously untrained new logs to validation. Fixed before any new features or model results.',
        'extra_val_logs': sorted(EXTRA_VAL), 'raw': stat_rows(raw), 'candidate': stat_rows(selected),
        'splits': splits, 'release_receipts': release_receipts,
        'exclusion_counts': dict(Counter(reason for e in excluded for reason in e['reasons'])),
        'duplicate_exposure_pairs': len(selected) - len(variants),
        'sampling': 'Retain distinct edited variants; use exposure_weight=1/variant_count in every common sample ledger. No cross-release exposure overlap.',
        'source_sha256': {str(p): sha(p) for p in sources},
        'preliminary_sha256': sha(DATA / 'preliminary.jsonl'),
        'limitations': ['All published scenes previously observed in frozen-model analysis.',
                        'Scene conditions are provisional descriptive labels, not learned expert groups.',
                        'Full semantic certification of every retained frame is not asserted.']})
    print(json.dumps({'stage': 'prepared', 'splits': splits}, ensure_ascii=False), flush=True)


def check_file(task):
    path = Path(task['path'])
    before = path.stat()
    blob = path.read_bytes()
    actual = hashlib.sha256(blob).hexdigest()
    if actual != task['expected_sha256']:
        raise ValueError(f'Hash mismatch: {path}')
    with Image.open(io.BytesIO(blob)) as im:
        im.load()
        size, mode = list(im.size), im.mode
        if size != [1600, 900]:
            raise ValueError(f'Unexpected size {size}: {path}')
        if task['role'] == 'mask':
            if mode != 'L':
                raise ValueError(f'Unexpected mask mode {mode}: {path}')
            bbox = im.getbbox()
            visible_pixels = sum(im.histogram()[1:])
        else:
            if mode != 'RGB':
                raise ValueError(f'Unexpected RGB mode {mode}: {path}')
            bbox, visible_pixels = None, None
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f'File changed while checking: {path}')
    return {'path': str(path), 'sha256': actual, 'size': size, 'mode': mode,
            'bytes': before.st_size, 'inode': before.st_ino, 'device': before.st_dev,
            'mtime_ns': before.st_mtime_ns, 'bbox': bbox, 'nonzero_mask_pixels': visible_pixels}


async def verify(workers, reuse_results=False):
    started = time.monotonic()
    tasks = readl(AUDIT / 'data_file_tasks.jsonl')
    uniques, links = {}, {}
    for task in tasks:
        stat = Path(task['path']).stat()
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key in uniques:
            assert uniques[key]['expected_sha256'] == task['expected_sha256']
            assert (uniques[key]['role'] == 'mask') == (task['role'] == 'mask')
        else:
            uniques[key] = task
        links[task['path']] = key
    completed, errors = {}, []
    out = AUDIT / 'data_file_results.jsonl'
    if reuse_results:
        for result in readl(out):
            key = (result['device'], result['inode'], result['bytes'], result['mtime_ns'])
            assert key in uniques and key not in completed
            assert result['sha256'] == uniques[key]['expected_sha256']
            completed[key] = result
    queue = asyncio.Queue()
    for key, task in uniques.items():
        if key not in completed:
            queue.put_nowait((key, task))
    pool = ThreadPoolExecutor(max_workers=workers)
    loop = asyncio.get_running_loop()
    def progress(status):
        save(AUDIT / 'data_progress.json', {'status': status, 'pid': os.getpid(),
            'paths': len(tasks), 'unique_inodes': len(uniques), 'checked': len(completed),
            'errors': len(errors), 'seconds': round(time.monotonic() - started, 2)})
    progress('running')
    with out.open('a' if reuse_results else 'w') as stream:
        async def worker():
            while True:
                try:
                    key, task = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    result = await loop.run_in_executor(pool, check_file, task)
                    completed[key] = result
                    stream.write(json.dumps(result) + '\n')
                except Exception as error:
                    errors.append({'path': task['path'], 'type': type(error).__name__, 'error': str(error)})
                finally:
                    queue.task_done()
                if (len(completed) + len(errors)) % 500 == 0:
                    stream.flush()
                    progress('running')
        await asyncio.gather(*(worker() for _ in range(workers)))
    pool.shutdown()
    if errors:
        save(AUDIT / 'data_file_errors.json', errors)
        progress('failed')
        raise RuntimeError(f'{len(errors)} files failed; see data_file_errors.json')
    by_path = {path: completed[key] for path, key in links.items()}
    raw = readl(AUDIT / 'data_source_records.jsonl')
    mask_categories = Counter()
    edited_without_visible_asset = []
    for record in raw:
        result = by_path[record['mask']]
        asset_visible = bool(result['nonzero_mask_pixels'])
        mask_categories[f'edited={record["edited"]},asset_visible={asset_visible}'] += 1
        assert record['edited'] == (record['files']['input']['sha256'] != record['files']['target']['sha256'])
        if not record['edited']:
            assert not asset_visible
        elif not asset_visible:
            group_audit = json.loads(Path(record['group_audit']).read_text())
            assert sha(record['group_audit']) == record['group_audit_sha256']
            source_view = next(v for v in group_audit['views'] if v['sample_data_token'] == record['sample_data_token'])
            assert source_view['unchanged'] is False and source_view['projected_visible_pixels'] == 0
            edited_without_visible_asset.append(record['id'])
    bbox_records = [{'pair_id': r['id'], 'bbox': by_path[r['mask']]['bbox'],
                    'nonzero_mask_pixels': by_path[r['mask']]['nonzero_mask_pixels'],
                    'asset_visible': bool(by_path[r['mask']]['nonzero_mask_pixels'])}
                   for r in raw]
    savel(AUDIT / 'data_mask_stats.jsonl', bbox_records)
    save(AUDIT / 'data_file_verification.json', {'status': 'passed',
        'scope': 'All input/target/gt/mask paths in both specified releases; every distinct physical inode hashed and fully PNG-decoded; shared inode paths inherit verified identical bytes.',
        'paths': len(tasks), 'unique_inodes': len(uniques), 'errors': 0,
        'all_image_dimensions': [1600, 900], 'rgb_mode': 'RGB', 'mask_mode': 'L',
        'edited_flags_match_changed_input_target_hash': True, 'unedited_input_equals_target_hash': True,
        'mask_categories': dict(mask_categories), 'edited_without_visible_asset_ids': edited_without_visible_asset,
        'edited_semantics': 'Input differs from unedited reconstruction; not identical to visible inserted-asset mask. Retain edited-empty-mask rows, report ROI as unavailable.',
        'reused_exact_stat_verified_results': reuse_results,
        'results_sha256': sha(out), 'file_tasks_sha256': sha(AUDIT / 'data_file_tasks.jsonl'),
        'seconds': round(time.monotonic() - started, 2)})
    progress('passed')
    print(json.dumps({'stage': 'file_verification', 'status': 'passed', 'unique_inodes': len(uniques)}), flush=True)


def freeze():
    preparation = json.loads((AUDIT / 'data_preparation.json').read_text())
    verification = json.loads((AUDIT / 'data_file_verification.json').read_text())
    review = json.loads((AUDIT / 'data_semantic_review.json').read_text())
    identity_check = json.loads((AUDIT / 'data_identity.json').read_text())
    assert verification['status'] == review['status'] == 'passed'
    assert identity_check['status'] == 'passed'
    assert sha(DATA / 'preliminary.jsonl') == preparation['preliminary_sha256']
    assert sha(AUDIT / 'data_file_tasks.jsonl') == verification['file_tasks_sha256']
    assert sha(AUDIT / 'data_file_results.jsonl') == verification['results_sha256']
    assert all(sha(p) == expected for p, expected in preparation['source_sha256'].items())
    stats = {r['pair_id']: r for r in readl(AUDIT / 'data_mask_stats.jsonl')}
    all_rows = readl(DATA / 'preliminary.jsonl')
    for row in all_rows:
        row.update({k: v for k, v in stats[row['id']].items() if k != 'pair_id'})
    manifests = {}
    for split in ('train', 'val', 'test'):
        rows = [r for r in all_rows if r['split'] == split]
        path = DATA / f'{split}.jsonl'
        savel(path, rows, immutable=True)
        manifests[split] = {'path': str(path), 'sha256': sha(path), **stat_rows(rows)}
    savel(DATA / 'all.jsonl', all_rows, immutable=True)
    receipt = {'status': 'passed', 'frozen_utc': datetime.now(timezone.utc).isoformat(),
               'manifests': manifests, 'all_sha256': sha(DATA / 'all.jsonl'),
               'preparation_sha256': sha(AUDIT / 'data_preparation.json'),
               'file_verification_sha256': sha(AUDIT / 'data_file_verification.json'),
               'semantic_review_sha256': sha(AUDIT / 'data_semantic_review.json'),
               'identity_check_sha256': sha(AUDIT / 'data_identity.json'),
               'script_sha256': sha(Path(__file__)),
               'supervision': 'input to gt; target is unedited reconstruction reference only',
               'split_invariants': ['log-disjoint', 'scene-disjoint', 'physical-exposure-disjoint', 'GT-hash-disjoint'],
               'sampling_weight': 'exposure_weight=1/retained_variants; identical common ledger for unified and bank',
               'scope': 'Data integrity, provenance and documented semantic exclusions; not exhaustive human certification.'}
    save(AUDIT / 'data_receipt.json', receipt)
    print(json.dumps({'stage': 'frozen', 'status': 'passed', 'splits': preparation['splits']}), flush=True)


def identity():
    nusc = Path('/mnt/public_data/nuScenes')
    metadata = nusc / 'v1.0-trainval'
    records = readl(AUDIT / 'data_source_records.jsonl')
    required = {r['sample_data_token'] for r in records}
    found = {}
    buffer = []
    keep = False
    with (metadata / 'sample_data.json').open() as stream:
        for line in stream:
            clean = line.strip()
            if clean == '{':
                buffer, keep = [line], False
            elif clean.startswith('"token":'):
                token = json.loads('{' + clean.rstrip(',') + '}')['token']
                keep = token in required
                if keep:
                    buffer.append(line)
            elif clean in ('},', '}'):
                if keep:
                    buffer.append('}')
                    entry = json.loads(''.join(buffer))
                    found[entry['token']] = entry
            elif keep:
                buffer.append(line)
    assert set(found) == required
    samples = {r['token']: r for r in json.loads((metadata / 'sample.json').read_text())}
    calibrated = {r['token']: r for r in json.loads((metadata / 'calibrated_sensor.json').read_text())}
    sensors = {r['token']: r for r in json.loads((metadata / 'sensor.json').read_text())}
    scenes = {r['token']: r for r in json.loads((metadata / 'scene.json').read_text())}
    for record in records:
        source = found[record['sample_data_token']]
        sample = samples[source['sample_token']]
        scene = scenes[sample['scene_token']]
        sensor = sensors[calibrated[source['calibrated_sensor_token']]['sensor_token']]
        assert scene['name'] == record['scene'] and scene['log_token'] == record['log']
        assert source['timestamp'] == record['timestamp_us']
        assert sensor['channel'] == record['camera']
        assert [source['width'], source['height']] == [1600, 900]
        assert (nusc / source['filename']).is_file()
    savel(AUDIT / 'data_physical_exposures.jsonl', [found[k] for k in sorted(found)])
    selected = readl(DATA / 'preliminary.jsonl')
    by_scene = defaultdict(list)
    for record in selected:
        if record['edited']:
            by_scene[record['scene']].append(record)
    representatives = []
    for name, rows in sorted(by_scene.items()):
        rows = sorted(rows, key=lambda r: (r['timestamp_us'], r['camera'], r['id']))
        record = rows[len(rows) // 2]
        source = found[record['sample_data_token']]
        original = nusc / source['filename']
        with Image.open(record['gt']) as gt, Image.open(original) as raw:
            exact = ImageChops.difference(gt.convert('RGB'), raw.convert('RGB')).getbbox() is None
        assert exact, f'GT differs from original physical exposure: {record["id"]}'
        with Image.open(record['mask']) as mask:
            bbox = mask.getbbox()
        assert bbox is not None
        representatives.append(dict(record, original_rgb=str(original), gt_pixel_exact=True, bbox=list(bbox)))
    savel(AUDIT / 'data_review_samples.jsonl', representatives)
    width, height, row_height = 1280, 1800, 180
    sheets = []
    for start in range(0, len(representatives), 10):
        canvas = Image.new('RGB', (width, height), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(representatives[start:start + 10]):
            y = j * row_height
            draw.text((2, y + 2), f'{row["scene"]} {row["dataset"]} {row["camera"]} {row["id"][:8]} | input, GT, input crop, GT crop', fill='black')
            box = row['bbox']
            dx, dy = max(10, (box[2] - box[0]) // 8), max(10, (box[3] - box[1]) // 8)
            box = (max(0, box[0] - dx), max(0, box[1] - dy), min(1600, box[2] + dx), min(900, box[3] + dy))
            for col, role in enumerate(('input', 'gt', 'input', 'gt')):
                with Image.open(row[role]) as im:
                    im = im.convert('RGB')
                    if col >= 2:
                        im = im.crop(box)
                    im.thumbnail((316, 158))
                    canvas.paste(im, (col * 320 + (320 - im.width) // 2, y + 20 + (158 - im.height) // 2))
        path = AUDIT / f'data_retained_review_{start // 10:02d}.jpg'
        canvas.save(path, quality=94)
        sheets.append(str(path))
    source_paths = [metadata / f'{name}.json' for name in ('sample_data', 'sample', 'calibrated_sensor', 'sensor', 'scene')]
    save(AUDIT / 'data_identity.json', {'status': 'passed', 'physical_exposures': len(found),
        'pairs_checked': len(records), 'checks': ['physical token', 'scene', 'capture log', 'camera', 'timestamp', 'native dimensions', 'original RGB existence'],
        'gt_pixel_exact_representatives': len(representatives), 'representative_scenes': len(by_scene),
        'gt_pixel_exact_scope': 'One retained edited median-time view per scene; no claim of full-image source equality for every pair.',
        'source_sha256': {str(p): sha(p) for p in source_paths}, 'review_sheets': sheets})
    print(json.dumps({'stage': 'identity', 'status': 'passed', 'physical_exposures': len(found), 'representatives': len(representatives)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'verify', 'identity', 'freeze'])
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--reuse-results', action='store_true')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'verify':
        assert 1 <= args.workers <= 24
        asyncio.run(verify(args.workers, args.reuse_results))
    elif args.stage == 'identity':
        identity()
    else:
        freeze()
