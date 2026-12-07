"""Hash-verified sparse display renders; tau400 is read, never inferred here."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import worker as frozen_worker


ROOT = frozen_worker.ROOT
OLD = frozen_worker.LEGACY
OUT = ROOT / 'review/selected'
LEGACY_TAUS = [100, 175, 250, 350]
sha = frozen_worker.sha
digest = frozen_worker.digest
require = frozen_worker.require
save_json = frozen_worker.save_json
read_json = frozen_worker.read_json


def image_info(path, expected_rgb=None, expected_file=None):
    from PIL import Image
    with Image.open(path) as image:
        require(image.mode == 'RGB' and image.size == (1024, 576), f'Invalid display image: {path}')
        rgb_sha = hashlib.sha256(image.tobytes()).hexdigest()
    file_sha = sha(path)
    require(expected_rgb is None or rgb_sha == expected_rgb, f'RGB mismatch: {path}')
    require(expected_file is None or file_sha == expected_file, f'PNG file mismatch: {path}')
    return dict(path=str(path), file_sha256=file_sha, rgb_sha256=rgb_sha, size=[1024, 576])


def context():
    protocol_path = ROOT / 'audit/protocol.json'
    selection_path = ROOT / 'audit/visual_keys.json'
    index_path = ROOT / 'audit/source_records.jsonl'
    protocol = read_json(protocol_path)
    selection = read_json(selection_path)
    require(protocol['grid'] == [100, 175, 250, 350, 400] and protocol['new_grid'] == [400], 'Grid differs')
    keys = selection['keys']
    require(len(keys) == len(set(keys)) == 6 and selection['selection_used_tau400'] is False,
            'Expected six preselected keys without tau400-based selection')
    old_identity = frozen_worker.legacy_identity()
    require(protocol['old_identity_sha256'] == digest(old_identity), 'Old identity differs from protocol')
    frozen = {}
    for line in index_path.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry['key'] in keys:
                require((entry['key'], entry['version']) not in frozen, 'Duplicate source index entry')
                frozen[(entry['key'], entry['version'])] = entry
    rows = {}
    manifest_hashes = {}
    for experiment, path in frozen_worker.MANIFESTS.items():
        manifest_hashes[experiment] = sha(path)
        require(manifest_hashes[experiment] == protocol['sources'][experiment]['sha256'], 'Manifest changed')
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row['key'] in keys:
                    require(row['key'] not in rows, 'Duplicate selected key')
                    rows[row['key']] = row
    require(set(rows) == set(keys) and len(frozen) == 10, 'Selection is not six keys / ten versions')
    items = []
    for key in keys:
        row = rows[key]
        for version in row['versions']:
            item = frozen_worker.read_old(row, version, manifest_hashes[row['experiment']], old_identity,
                                          frozen[(key, version)])
            item['manifest_sha256'] = manifest_hashes[row['experiment']]
            item['stem'] = item['old_path'].stem
            items.append(item)
    identity = dict(protocol_sha256=sha(protocol_path), selection_sha256=sha(selection_path),
                    source_records_sha256=sha(index_path), source_identity_sha256=digest(old_identity),
                    source_worker_sha256=sha(frozen_worker.__file__), renderer_sha256=sha(__file__),
                    input_preprocessing=old_identity['preprocessing'], history=0, batch=1,
                    generated_taus=LEGACY_TAUS, copied_taus=[400], metrics_recomputed=False)
    return identity, items


def receipt_path(item):
    return OUT / 'receipts' / (item['stem'] + '.json')


def load_receipt(item, identity):
    path = receipt_path(item)
    if not path.exists():
        return dict(key=item['row']['key'], experiment=item['row']['experiment'], scene=item['row']['scene'],
                    camera=item['row']['camera'], exposure_token=item['row']['exposure_token'],
                    version=item['version'], identity=identity, source_record_path=str(item['old_path']),
                    source_record_sha256=item['old_sha'], source=item['old']['source'], sources={}, predictions={})
    result = read_json(path)
    require(result['key'] == item['row']['key'] and result['version'] == item['version'], 'Receipt key differs')
    require(result['source_record_sha256'] == item['old_sha'] and result['source'] == item['old']['source'],
            'Receipt source differs')
    for name in ('protocol_sha256', 'selection_sha256', 'source_records_sha256', 'source_identity_sha256',
                 'source_worker_sha256', 'input_preprocessing', 'history', 'batch'):
        require(result['identity'][name] == identity[name], f'Receipt identity changed: {name}')
    for ref in result['sources'].values():
        image_info(ref['path'], ref['rgb_sha256'], ref['file_sha256'])
    for tau, ref in result['predictions'].items():
        require(int(tau) in LEGACY_TAUS + [400], 'Unexpected display tau')
        image_info(ref['path'], ref['rgb_sha256'], ref['file_sha256'])
        if int(tau) in LEGACY_TAUS:
            candidate = next(c for c in item['old']['candidates'] if c['tau'] == int(tau))
            require(ref['rgb_sha256'] == candidate['prediction_rgb_sha256'], 'Legacy receipt hash differs')
    return result


def collect_400(item, identity, copy=False):
    path = frozen_worker.record_path(ROOT / 'runs', item['row'], item['version'])
    if not path.exists():
        return None
    record = read_json(path)
    new_identity = record['identity']
    for name, expected in (
        ('protocol_sha256', identity['protocol_sha256']), ('worker_sha256', identity['source_worker_sha256']),
        ('source_records_sha256', identity['source_records_sha256']),
        ('source_numerical_identity_sha256', identity['source_identity_sha256']), ('inference_taus', [400])):
        require(new_identity[name] == expected, f'New tau400 identity mismatch: {name}')
    frozen_worker.verify_saved(path, item, new_identity, item['manifest_sha256'], needs_image=True)
    candidate = record['candidates'][0]
    ref = image_info(candidate['image_path'], candidate['prediction_rgb_sha256'], candidate['image_sha256'])
    if copy:
        destination = OUT / 'images' / f'{item["stem"]}_tau400.png'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            image_info(destination, candidate['prediction_rgb_sha256'], candidate['image_sha256'])
        else:
            tmp = destination.with_suffix('.tmp.png')
            shutil.copyfile(candidate['image_path'], tmp)
            tmp.replace(destination)
        ref = image_info(destination, candidate['prediction_rgb_sha256'], candidate['image_sha256'])
    ref.update(source='formal_tau400_saved_png', source_record=str(path), source_record_sha256=sha(path),
               source_image_path=candidate['image_path'], actual_sigma=candidate['actual_sigma'],
               actual_dit_time=candidate['actual_dit_time'], dit_calls=candidate['dit_calls'])
    return ref


def render_legacy(items, identity):
    plans = [(item, load_receipt(item, identity)) for item in items]
    needs_sources = any(set(receipt['sources']) != {'input', 'gt'} for _, receipt in plans)
    missing = sum(str(tau) not in receipt['predictions'] for _, receipt in plans for tau in LEGACY_TAUS)
    print(json.dumps(dict(event='legacy_pending', predictions=missing, source_images_needed=needs_sources)), flush=True)
    if not missing and not needs_sources:
        return
    sys.path.insert(0, str(OLD / 'code'))
    sys.path.insert(1, str(frozen_worker.BASE / 'code'))
    import torch
    import engine
    require(engine.numerical_identity()['engine_sha256'] == identity_engine_hash(items), 'Wrong legacy engine')
    runner = None
    if missing:
        weights_receipt = ROOT / 'runs/provenance/weights.json'
        verified = read_json(weights_receipt) if weights_receipt.exists() else None
        expected = items[0]['old']['identity']['weights_sha256']
        if not verified or verified.get('stamp') != frozen_worker.file_stamp(frozen_worker.WEIGHTS) or verified.get('sha256') != expected:
            require(sha(frozen_worker.WEIGHTS) == expected, 'Frozen weight hash differs')
        runner = engine.Runner()
    with torch.inference_mode():
        for item, receipt in plans:
            for role in ('input', 'gt'):
                if role not in receipt['sources']:
                    # Exact old preprocessing, including its tensor round-trip.
                    source = engine.load_image(item['old']['source'][role])[None]
                    rgb = engine.rgb_bytes(source)
                    path = OUT / 'images' / f'{item["stem"]}_{role}.png'
                    engine.save_rgb(rgb, path)
                    receipt['sources'][role] = image_info(path)
                    receipt['sources'][role].update(source_path=item['old']['source'][role],
                                                   source_sha256=item['old']['source'][role + '_sha256'],
                                                   preprocessing='legacy core.load_image then engine.rgb_bytes')
                    save_json(receipt_path(item), receipt)
            pending = [tau for tau in LEGACY_TAUS if str(tau) not in receipt['predictions']]
            if not pending:
                continue
            source = engine.load_image(item['old']['source']['input'])[None, :, None].cuda().to(torch.bfloat16)
            for tau in pending:
                pred, event = runner.predict(source, tau)
                rgb = engine.rgb_bytes(pred)
                rgb_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
                old = next(c for c in item['old']['candidates'] if c['tau'] == tau)
                if rgb_sha != old['prediction_rgb_sha256']:
                    failure = dict(status='failed', key=item['row']['key'], version=item['version'], tau=tau,
                                   actual_rgb_sha256=rgb_sha, expected_rgb_sha256=old['prediction_rgb_sha256'],
                                   event=event, identity=identity)
                    save_json(OUT / 'failures' / f'{item["stem"]}_tau{tau}.json', failure)
                    raise RuntimeError(f'Legacy replay RGB differs: {item["row"]["key"]} {item["version"]} t{tau}')
                path = OUT / 'images' / f'{item["stem"]}_tau{tau}.png'
                engine.save_rgb(rgb, path)
                receipt['predictions'][str(tau)] = dict(image_info(path, rgb_sha), source='hash_verified_legacy_replay',
                                                       expected_prediction_rgb_sha256=old['prediction_rgb_sha256'], event=event)
                save_json(receipt_path(item), receipt)
                print(json.dumps(dict(event='verified_legacy_image', key=item['row']['key'],
                                      version=item['version'], tau=tau, rgb_sha256=rgb_sha)), flush=True)
                del pred, rgb
            del source


def identity_engine_hash(items):
    return items[0]['old']['identity']['engine_sha256']


def build_panels(items, receipts):
    from PIL import Image, ImageDraw, ImageFont
    font_path = Path('/mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1/runtime/sysroot/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    font = ImageFont.truetype(str(font_path), 21)
    small = ImageFont.truetype(str(font_path), 18)
    groups = {}
    for item, receipt in zip(items, receipts):
        groups.setdefault(item['row']['scene'], []).append((item, receipt))
    require(len(groups) == 4, 'Expected exactly four scene panels')
    order = sorted(groups, key=lambda scene: (all(i['row']['experiment'] == 'next50' for i, _ in groups[scene]), scene))
    panels = []
    for rank, scene in enumerate(order, start=1):
        entries = groups[scene]
        entries.sort(key=lambda pair: (pair[0]['row']['experiment'], pair[0]['version'] != 'production'))
        require(len({(i['row']['exposure_token'], i['row']['camera'], i['old']['source']['gt_sha256'])
                     for i, _ in entries}) == 1, f'Panel does not share an exposure/GT: {scene}')
        tile_w, tile_h, gutter, left, top, row_step = 384, 216, 8, 168, 74, 232
        canvas = Image.new('RGB', (left + 7 * tile_w + 6 * gutter + 12, top + len(entries) * row_step + 10), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 9), f'{scene}  |  {entries[0][0]["row"]["camera"]}', fill='black', font=font)
        labels = ['Input', '100', '175', '250', '350', '400', 'GT']
        for col, label in enumerate(labels):
            draw.text((left + col * (tile_w + gutter) + 8, 44), label, fill='black', font=font)
        for row, (item, receipt) in enumerate(entries):
            experiment = item['row']['experiment']
            label = ('A target' if experiment == 'A' else 'B input' if experiment == 'B' else 'input')
            draw.multiline_text((12, top + row * row_step + 62), f'{label}\n{item["version"]}', fill='black', font=small, spacing=9)
            refs = [receipt['sources']['input']] + [receipt['predictions'][str(t)] for t in LEGACY_TAUS + [400]] + [receipt['sources']['gt']]
            for col, ref in enumerate(refs):
                with Image.open(ref['path']) as source:
                    thumbnail = source.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(thumbnail, (left + col * (tile_w + gutter), top + row * row_step))
        path = OUT / 'panels' / f'{rank:02d}_{scene}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)
        panels.append(dict(scene=scene, path=str(path), sha256=sha(path), size=list(canvas.size),
                           keys=[i['row']['key'] for i, _ in entries], layout='Input,100,175,250,350,400,GT',
                           overview_resampling='LANCZOS 384x216; original display PNGs retained at 1024x576'))
    (OUT / 'README.md').write_text(
        '# 少量场景时间步对照\n\n4 个场景各 1 张白底总览；原始评测尺寸单张图保存在 images/，可放大查看细节。'
        '\n\n列为输入、100、175、250、350、400、实拍 GT。主实验每场景四行：A target 的 production/5k、'
        'B input 的 production/5k。A target 是未编辑重建输入，B input 是资产回插输入；评分参考均为实拍 GT。'
        '\n\n旧四档逐图匹配原记录 RGB SHA256；400 仅来自正式新结果已保存 PNG，未在本展示脚本重跑。'
        '总览缩小仅用于排版，单张 PNG 保留 1024×576。未根据哪个时间步效果更好挑选局部裁切。\n')
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-only', action='store_true', help='Generate/verify old four taus; do not require 400 or build incomplete panels')
    parser.add_argument('--panels-only', action='store_true', help='CPU-only; requires existing legacy display images and actual formal tau400 PNGs')
    parser.add_argument('--dry-run', action='store_true', help='Read-only source/availability checks, no torch/GPU')
    args = parser.parse_args()
    require(not (args.legacy_only and args.panels_only), 'Choose legacy-only or panels-only')
    identity, items = context()
    missing400 = [dict(key=i['row']['key'], version=i['version']) for i in items if collect_400(i, identity) is None]
    if args.dry_run:
        print(json.dumps(dict(status='dry_run_passed', keys=6, versions=len(items), legacy_images=4 * len(items),
                              missing_tau400=missing400, identity=identity)), flush=True)
        return
    if not args.legacy_only:
        require(not missing400, f'Formal tau400 PNGs not ready for {len(missing400)} versions; use --legacy-only first')
    with frozen_worker.lock_file(OUT / 'render.lock'):
        if not args.panels_only:
            render_legacy(items, identity)
        receipts = []
        for item in items:
            receipt = load_receipt(item, identity)
            require(set(receipt['sources']) == {'input', 'gt'} and
                    all(str(tau) in receipt['predictions'] for tau in LEGACY_TAUS), 'Legacy display images are incomplete')
            if not args.legacy_only:
                receipt['predictions']['400'] = collect_400(item, identity, copy=True)
                save_json(receipt_path(item), receipt)
            receipts.append(receipt)
        panels = [] if args.legacy_only else build_panels(items, receipts)
        summary = dict(status='legacy_complete' if args.legacy_only else 'complete', identity=identity,
                       completed_at=time.time(), trained=False, metrics_recomputed=False,
                       legacy_hash_verified_images=40, actual_tau400_images=0 if args.legacy_only else 10,
                       receipts=[dict(path=str(receipt_path(i)), sha256=sha(receipt_path(i))) for i in items], panels=panels)
        save_json(OUT / 'receipt.json', summary)
        print(json.dumps(dict(status=summary['status'], legacy_images=40,
                              tau400_images=summary['actual_tau400_images'], panels=len(panels))), flush=True)


if __name__ == '__main__':
    main()
