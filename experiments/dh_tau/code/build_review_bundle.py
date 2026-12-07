"""Export immutable experimental evidence to the standalone tau review package.

CPU/Pillow only. Outputs are byte-copied/reflinked PNGs (never hardlinks);
input/GT are RGB LANCZOS 1024x576 PNGs. This exports measured values without
rounding or fitting. Refresh may add completed supplements, never main numbers.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from PIL import Image

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
WORKSPACE = ROOT.parent
DEFAULT = ROOT / 'review/20261202_tau_v1'
GRID = [50, 100, 175, 250, 350, 500, 750]
METRICS = ('lpips', 'psnr', 'ssim')
MIN_FREE = 15 * 1024**3
SOURCES = {}
SOURCES_LOCK = threading.Lock()
EXAMPLES = {}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def source_name(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(WORKSPACE))
    except ValueError:
        return path.name


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def track(path):
    path = Path(path)
    value = sha(path)
    with SOURCES_LOCK:
        SOURCES[source_name(path)] = value
    return value


def read(path):
    track(path)
    return json.loads(Path(path).read_text())


def jsonl(path):
    track(path)
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def csv_rows(path):
    track(path)
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def disk_budget(path, additional=0):
    free = shutil.disk_usage(path).free
    require(free - additional >= MIN_FREE, f'Export stopped to retain 15 GiB free; currently {free / 2**30:.2f} GiB')


def metrics(row, prefix=''):
    return {key: float(row[prefix + key]) for key in METRICS}


def typed_row(row):
    output = {}
    for key, value in row.items():
        if value == '':
            output[key] = None
        elif key in ('tau', 'frames', 'scenes') and value.lstrip('-').isdigit():
            output[key] = int(value)
        elif key in METRICS or any(key.startswith(prefix) for prefix in ('lpips_', 'input_', 'asset_', 'relative_')):
            try:
                output[key] = float(value)
            except ValueError:
                output[key] = value
        else:
            output[key] = value
    return output


def example_choices():
    single = read(ROOT / 'reports/visuals/selection.json')
    chosen = [r['id'] for r in single if r['reason'].startswith('fixed_hash_sample_')]
    chosen += [next(r['id'] for r in single if r['reason'] == reason)
               for reason in ('largest_oracle_headroom', 'nearly_flat')]
    temporal = read(ROOT / 'reports/temporal/rollouts_B/provenance.json')
    controlled = read(ROOT / 'reports/controlled/fixed_panels/selection.json')
    require(len(set(chosen)) == 6 and len(temporal['sequences']) == 4 and len(controlled['ids']) == 3, 'Fixed example coverage')
    return {'singleIds': chosen, 'temporalIds': [r['sequence_id'] for r in temporal['sequences']],
            'controlledIds': controlled['ids'],
            'selectionRule': '单帧：原4场景固定SHA样本＋最大oracle余量＋近乎平坦各1例；时序：原4场景固定CAM_FRONT优先片段；受控：原3场景最小ID。展示案例不改变全量统计。'}


class Media:
    def __init__(self, page, old=None):
        self.page = page
        self.entries = dict(old or {})
        self.locks = {}
        self.guard = threading.Lock()
        self.checked = set()

    def lock(self, relative):
        with self.guard:
            return self.locks.setdefault(relative, threading.Lock())

    def verified_existing(self, relative):
        path = self.page / relative
        entry = self.entries.get(relative)
        if path.exists() and entry:
            if relative not in self.checked:
                require(sha(path) == entry['sha256'], f'Package media changed: {relative}')
                self.checked.add(relative)
            return True
        return False

    def finish(self, relative, source, source_hash, operation):
        target = self.page / relative
        entry = {'path': relative, 'sha256': sha(target), 'bytes': target.stat().st_size,
                 'source': source_name(source), 'source_sha256': source_hash, 'operation': operation}
        self.entries[relative] = entry
        self.checked.add(relative)
        return relative

    def copy_png(self, source, expected):
        source = Path(source)
        relative = f'media/output/{expected}.png'
        with self.lock(relative):
            if self.verified_existing(relative):
                require(self.entries[relative]['sha256'] == expected, 'Copied PNG receipt mismatch')
                return relative
            require(sha(source) == expected, f'Upstream output PNG hash mismatch: {source}')
            disk_budget(self.page, source.stat().st_size)
            target = self.page / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                require(sha(target) == expected, f'Unexpected existing PNG differs: {relative}')
                operation = 'existing_exact_copy_verified'
            else:
                temp = target.with_name(f'.{target.name}.{threading.get_ident()}.tmp')
                operation = 'reflink_exact_bytes'
                try:
                    with source.open('rb') as src, temp.open('wb') as dst:
                        fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())
                except OSError:
                    operation = 'copy_exact_bytes'
                    shutil.copyfile(source, temp)
                require(sha(temp) == expected, f'PNG copy bytes changed: {source}')
                temp.replace(target)
            require((source.stat().st_dev, source.stat().st_ino) != (target.stat().st_dev, target.stat().st_ino), 'Hardlinks forbidden')
            return self.finish(relative, source, expected, operation)

    def normalized(self, source, expected, thumb=False):
        source = Path(source)
        relative = f'media/{"thumbnail" if thumb else "source"}/{expected}.png'
        with self.lock(relative):
            if self.verified_existing(relative):
                return relative
            require(sha(source) == expected, f'Upstream input/GT hash mismatch: {source}')
            disk_budget(self.page, 4 * 1024**2)
            target = self.page / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(f'.{target.name}.{threading.get_ident()}.tmp')
            with Image.open(source) as image:
                image = image.convert('RGB').resize((1024, 576), Image.Resampling.LANCZOS)
                if thumb:
                    image = image.resize((256, 144), Image.Resampling.LANCZOS)
                image.save(temp, format='PNG', compress_level=3)
            if target.exists():
                require(sha(target) == sha(temp), 'Existing normalized media differs')
                temp.unlink()
            else:
                temp.replace(target)
            return self.finish(relative, source, expected, 'RGB_LANCZOS_1024x576_then_thumbnail_256x144' if thumb else 'RGB_LANCZOS_1024x576')

    def input_gt(self, record):
        return {role: self.normalized(record['paths'][role], record['files'][role]['sha256']) for role in ('input', 'gt')}


def build_main(media, workers):
    manifest = {r['exposure_id']: r for r in jsonl(ROOT / 'audit/test.jsonl')}
    choices = {r['id']: r for r in csv_rows(ROOT / 'reports/test_frame_choices_and_regret.csv')}
    require(len(manifest) == len(choices) == 1635 and set(manifest) == set(choices), 'Main test ID coverage')
    selection = read(ROOT / 'audit/selection.json')
    protocol = read(ROOT / 'audit/protocol.json')
    report_identity = read(ROOT / 'reports/report_identity.json')
    require(report_identity['selection_sha256'] == sha(ROOT / 'audit/selection.json'), 'Report selection changed')
    extended = read(ROOT / 'reports/extended/summary.json')
    group = read(ROOT / 'reports/gt_quality_diagnostic_summary.json')
    policies = [{'key': r['policy'], 'label': r['label'], **metrics(r), 'inferenceKnown': r['policy'] != 'frame_oracle'}
                for r in csv_rows(ROOT / 'reports/test_policies.csv')]
    policies.append({'key': 'gt_group_fixed', 'label': 'GT离线质量组固定（诊断）',
                     **metrics(group['test_group_fixed']['scene_equal']), 'inferenceKnown': False})
    order = ('input', 'default_250', 'global_fixed', 'gt_group_fixed', 'frame_oracle')
    policies.sort(key=lambda r: order.index(r['key']))
    curves = [{'split': r['split'], 'tau': int(r['tau']), **metrics(r)} for r in csv_rows(ROOT / 'reports/candidate_scene_equal.csv')]
    require(len(curves) == 14, 'Main candidate curve coverage')
    done = [0]
    def export(sid):
        record, choice = manifest[sid], choices[sid]
        selected = sid in EXAMPLES['singleIds']
        image_paths = media.input_gt(record) if selected else {}
        values, asset = {}, None
        for tau in GRID:
            directory = ROOT / f'runs/single/test/tau_{tau}'
            row = read(directory / f'rows/{sid}.json')
            require(row['id'] == sid and row['tau'] == tau and row['protocol'] == 'single_history0', 'Wrong main row identity')
            if selected:
                image_paths[str(tau)] = media.copy_png(directory / f'images/{sid}.png', row['image_sha256'])
            values[str(tau)] = metrics(row)
            if tau == 250:
                input_metrics, asset = metrics(row, 'input_'), row['roi']
        require(min(GRID, key=lambda t: (values[str(t)]['lpips'], t)) == int(choice['oracle_tau']), 'Oracle choice/source mismatch')
        result = {'id': sid, 'scene': record['scene'], 'camera': record['camera'], 'edited': record['edited'],
                  'inputLpips': float(choice['input_lpips']), 'oracleTau': int(choice['oracle_tau']),
                  'delta': float(choice['oracle_gain_vs_global']), 'margin': float(choice['winner_margin']),
                  'qualityGroup': choice['offline_gt_quality_group'], 'metrics': values, 'inputMetrics': input_metrics,
                  'images': image_paths, 'selectedExample': selected,
                  'crops': {'asset': asset, 'background': None}}
        if selected:
            result['thumbnail'] = media.normalized(record['paths']['input'], record['files']['input']['sha256'], thumb=True)
        with media.guard:
            done[0] += 1
            if done[0] % 100 == 0:
                print(json.dumps({'stage': 'main', 'frames': done[0], 'total': 1635, 'freeGiB': round(shutil.disk_usage(media.page).free / 2**30, 2)}), flush=True)
        return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(export, sorted(manifest)))
    point = extended['point_estimates']
    summary = {'policies': policies, 'curves': curves, 'oracleGain': point['oracle_gain_vs_global'],
               'oracleGainPercent': point['oracle_gain_vs_global_percent'], 'groupGain': point['group_gain_vs_global'],
               'rGroup': point['r_group'], 'winnerCounts': {str(t): sum(r['oracleTau'] == t for r in records) for t in GRID},
               'sceneBootstrap': extended['scene_bootstrap']['intervals'], 'qualityGroupTau': selection['gt_quality_diagnostic']['tau_by_group']}
    return {'schema': 1, 'grid': GRID, 'meta': {'title': 'DiffusionHarmonizer 时间步实验审片', 'globalTau': selection['global_tau'],
                'width': 1024, 'height': 576, 'testFrames': 1635, 'testScenes': 4, 'protocol': 'single_history0',
                'caveats': ['主表先对场景内帧取均值，再对4个场景等权；筛选统计仅描述当前帧集。',
                            'GT分组与逐帧oracle依赖真实目标，是离线诊断及潜在上限，并非已实现的自适应提升。',
                            'LPIPS/PSNR/SSIM来自保存PNG量化前的原始指标，显示图像为无损PNG。',
                            'edited表示资产编辑状态，不代表退化质量；资产上下文对GT差异不能直接称为资产保真度。',
                            '模型、权重、主干前向次数固定；没有训练新分支或专家。'],
                'metricProtocol': protocol['metric']}, 'summary': summary, 'records': records,
            'temporal': {'status': 'pending', 'strategies': [], 'sequences': []},
            'controlled': {'status': 'pending', 'summary': [], 'records': [], 'selection': {}},
            'region': {'status': 'pending', 'summary': {}}}


def main_fingerprint(data):
    records = [{**{key: value for key, value in r.items() if key != 'region'}, 'crops': {'asset': r['crops']['asset']}}
               for r in data['records']]
    return digest({'grid': data['grid'], 'globalTau': data['meta']['globalTau'], 'summary': data['summary'], 'records': records})


def numeric_fingerprint(data):
    records = [{**{key: value for key, value in r.items() if key not in ('region', 'images', 'thumbnail', 'selectedExample')},
                'crops': {'asset': r['crops']['asset']}} for r in data['records']]
    return digest({'grid': data['grid'], 'globalTau': data['meta']['globalTau'], 'summary': data['summary'], 'records': records})


def supplement_temporal(data, media):
    marker = ROOT / 'reports/temporal/complete.json'
    if not marker.exists():
        return
    complete = read(marker)
    require(complete['status'] == 'complete' and complete['summary_sha256'] == sha(ROOT / 'reports/temporal/summary.json'), 'Temporal completion mismatch')
    manifest = {r['exposure_id']: r for r in jsonl(ROOT / 'audit/test.jsonl')}
    sequences = read(ROOT / 'audit/sequences.json')
    require(len(sequences['splits']['test']) == 48, 'Temporal expected 48 test clips')
    result = []
    for sequence in sequences['splits']['test']:
        selected = sequence['sequence_id'] in EXAMPLES['temporalIds']
        frames = []
        trajectories = {}
        for tau in GRID:
            base = ROOT / 'runs/temporal/test/B' / f'tau_{tau}' / sequence['scene'] / sequence['camera'] / sequences['dataset_version'] / sequence['sequence_id']
            identity, completion = read(base / 'identity.json'), read(base / 'complete.json')
            require(identity['frames'] == sequence['frames'] and not identity['engineering_only'] and completion['frames'] == len(sequence['frames']), 'Incomplete B trajectory')
            trajectories[tau] = base
        for index, sid in enumerate(sequence['frames']):
            images = media.input_gt(manifest[sid]) if selected else {}
            values = {}
            for tau in GRID:
                row = read(trajectories[tau] / f'rows/{sid}.json')
                require(row['id'] == sid and row['frame_index'] == index and row['protocol'] == 'B' and row['tau'] == tau, 'Wrong B frame identity')
                require(row['history_frames'] == (4 if index >= 4 else 0), 'Wrong B history coverage')
                if selected:
                    images[str(tau)] = media.copy_png(trajectories[tau] / f'images/{sid}.png', row['image_sha256'])
                values[str(tau)] = metrics(row)
            frames.append({'id': sid, 'images': images, 'metrics': values, 'historyFrames': 4 if index >= 4 else 0})
        result.append({'id': sequence['sequence_id'], 'scene': sequence['scene'], 'camera': sequence['camera'],
                       'timestampsUs': sequence['timestamp_us'], 'frames': frames, 'selectedExample': selected})
    strategies = [{**typed_row(r), 'policy': r['strategy']} for r in csv_rows(ROOT / 'reports/temporal/test_strategies.csv')]
    curves = [typed_row(r) for r in csv_rows(ROOT / 'reports/temporal/curves.csv') if r['stage'] == 'fifth_and_later']
    require(len(curves) == 28, 'Full-history temporal curve coverage')
    data['temporal'] = {'status': 'complete', 'strategies': strategies, 'sequences': result,
                        'curves': curves, 'curvesStage': 'fifth_and_later',
                        'scope': '仅完整B独立滚动轨迹；A统计单独列出。没有逐帧拼接B oracle。'}


def supplement_controlled(data, media):
    marker = ROOT / 'reports/controlled/complete.json'
    if not marker.exists():
        return
    complete = read(marker)
    require(complete['status'] == 'complete' and complete['summary_sha256'] == sha(ROOT / 'reports/controlled/summary.json'), 'Controlled completion mismatch')
    samples = [r for r in jsonl(ROOT / 'audit/controlled_manifest.jsonl') if r['split'] == 'test']
    require(len(samples) == 24, 'Controlled expected 24 test views')
    records = []
    main = {r['id']: r for r in data['records']}
    for sample in sorted(samples, key=lambda r: r['id']):
        sid = sample['id']
        selected = sid in EXAMPLES['controlledIds']
        images = {'production': media.input_gt(sample['primary']) if selected else {},
                  'step5000': media.input_gt(sample) if selected else {}}
        values = {'production': main[sid]['metrics'], 'step5000': {}}
        input_values = {'production': main[sid]['inputMetrics']}
        for tau in GRID:
            base = ROOT / f'runs/controlled/step5000/test/tau_{tau}'
            row = read(base / f'rows/{sid}.json')
            require(row['id'] == sid and row['tau'] == tau and row['gt_sha256'] == sample['files']['gt']['sha256'], 'Controlled row source mismatch')
            if selected:
                images['step5000'][str(tau)] = media.copy_png(base / f'images/{sid}.png', row['image_sha256'])
                nominal_base = ROOT / f'runs/single/test/tau_{tau}'
                nominal = read(nominal_base / f'rows/{sid}.json')
                images['production'][str(tau)] = media.copy_png(nominal_base / f'images/{sid}.png', nominal['image_sha256'])
            values['step5000'][str(tau)] = metrics(row)
            input_values['step5000'] = metrics(row, 'input_')
        if selected:
            require(images['production']['gt'] == images['step5000']['gt'], 'Controlled GT display differs')
        records.append({'id': sid, 'scene': sample['scene'], 'camera': sample['camera'], 'images': images,
                        'metrics': values, 'inputMetrics': input_values, 'selectedExample': selected})
    selected = read(ROOT / 'audit/controlled_selection.json')
    strategies = [{**typed_row(r), 'policy': r['strategy']} for r in csv_rows(ROOT / 'reports/controlled/test_strategies.csv')]
    data['controlled'] = {'status': 'complete', 'summary': strategies, 'records': records,
                          'selection': {'mainGlobalTau': selected['main_global_tau'], 'controlledGlobalTau': selected['controlled_global_tau'],
                                        'tauByStage': selected['tau_by_stage'], 'scope': selected['stagewise_scope']},
                          'scope': '24个匹配测试视角、3场景；两版本均未编辑且GT相同。并非已验证同一训练随机轨迹的纯因果对照。'}


def supplement_regions(data):
    marker = ROOT / 'reports/regions/summary.json'
    if not marker.exists():
        return
    summary = read(marker)
    require(summary['total_frames'] == 1635, 'Incomplete region summary')
    frames = {r['id']: r for r in csv_rows(ROOT / 'reports/regions/paired_region_preferences.csv')}
    require(set(frames) == {r['id'] for r in data['records']}, 'Region exact ID coverage')
    for record in data['records']:
        row = read(ROOT / f'runs/region_diagnostics/rows/{record["id"]}.json')
        require(row['asset_box'] == record['crops']['asset'], 'Region asset crop differs from primary source')
        record['crops']['background'] = row['background_box']
        record['region'] = {'assetTau': int(frames[record['id']]['asset_tau']) if frames[record['id']]['asset_tau'] else None,
                            'backgroundTau': int(frames[record['id']]['background_tau']) if frames[record['id']]['background_tau'] else None}
    data['region'] = {'status': 'complete', 'summary': {k: v for k, v in summary.items() if k != 'plan'},
                     'scope': '裁剪坐标来自实际区域诊断；背景是保守编辑支持区外裁剪，不保证正确背景；不拼接区域赢家结果。'}


def load_index(path):
    text = Path(path).read_text().strip()
    prefix = 'window.__VIZ_DATA__='
    require(text.startswith(prefix) and text.endswith(';'), 'Unexpected window bundle format')
    return json.loads(text[len(prefix):-1])


def write_index(path, data):
    # Equivalent to skill bundle_data.write_global; no rounding, safe classic script.
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    payload = payload.replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    tmp = Path(path).with_suffix('.tmp.js')
    tmp.write_text('window.__VIZ_DATA__=' + payload + ';\n')
    tmp.replace(path)


def validate_paths(data, page):
    referenced = set()
    def add(images):
        for path in images.values():
            require(isinstance(path, str) and path.startswith('media/') and '..' not in Path(path).parts and not Path(path).is_absolute(), 'Escaping or absolute media path')
            require((page / path).is_file(), f'Missing packaged media {path}')
            referenced.add(path)
    for row in data['records']:
        add(row['images'])
        if row.get('thumbnail'):
            add({'thumbnail': row['thumbnail']})
    for sequence in data['temporal']['sequences']:
        for frame in sequence['frames']:
            add(frame['images'])
    for row in data['controlled']['records']:
        for images in row['images'].values():
            add(images)
    return referenced


def compact_examples(data):
    data['examples'] = EXAMPLES
    for row in data['records']:
        row['selectedExample'] = row['id'] in EXAMPLES['singleIds']
        if not row['selectedExample']:
            row['images'] = {}
            row.pop('thumbnail', None)
    for sequence in data['temporal']['sequences']:
        sequence['selectedExample'] = sequence['id'] in EXAMPLES['temporalIds']
        if not sequence['selectedExample']:
            for frame in sequence['frames']:
                frame['images'] = {}
    for row in data['controlled']['records']:
        row['selectedExample'] = row['id'] in EXAMPLES['controlledIds']
        if not row['selectedExample']:
            row['images'] = {'production': {}, 'step5000': {}}


def main():
    global EXAMPLES
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--refresh-supplements', action='store_true')
    args = parser.parse_args()
    require(1 <= args.workers <= 8, 'Use 1..8 CPU threads')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    page = output / 'page'
    page.mkdir(exist_ok=True)
    with (output / '.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        disk_budget(output)
        old = read(output / 'receipt.json') if (output / 'receipt.json').exists() else None
        entries = {r['path']: r for r in jsonl(output / 'media_manifest.jsonl')} if old else {}
        media = Media(page, entries)
        EXAMPLES = example_choices()
        if args.refresh_supplements:
            require(old is not None, 'Initial main bundle is required before supplement refresh')
            data = load_index(page / 'data_index.js')
            for name, expected in old['main_upstream_sha256'].items():
                require(sha(WORKSPACE / name) == expected, f'Frozen main source changed: {name}')
            require(main_fingerprint(data) == old['main_bundle_sha256'], 'Existing main values changed')
            numeric_hash = numeric_fingerprint(data)
            if old.get('main_numeric_sha256'):
                require(numeric_hash == old['main_numeric_sha256'], 'Frozen main numerical data changed')
            main_sources = old['main_upstream_sha256']
        else:
            require(not (page / 'data_index.js').exists(), 'Existing iteration: use --refresh-supplements; delivered editions require new output directory')
            data = build_main(media, args.workers)
            numeric_hash, main_sources = numeric_fingerprint(data), dict(SOURCES)
        supplement_temporal(data, media)
        supplement_controlled(data, media)
        supplement_regions(data)
        compact_examples(data)
        require(numeric_fingerprint(data) == numeric_hash, 'Supplement/display update changed frozen main numerical data')
        main_hash = main_fingerprint(data)
        now = datetime.now(timezone.utc).isoformat()
        data['meta']['generatedAt'] = now
        referenced = validate_paths(data, page)
        for relative in referenced:
            require(media.verified_existing(relative), 'Missing media receipt or checksum')
        write_index(page / 'data_index.js', data)
        removed_count = removed_bytes = 0
        # Authorized compact-page revision: remove only our recorded generated
        # files inside this page that no longer appear in any display reference.
        for relative in list(media.entries):
            if relative in referenced:
                continue
            target = page / relative
            require(not target.is_symlink() and target.resolve().is_relative_to((page / 'media').resolve()), 'Unsafe generated-media pruning path')
            require(target.is_file(), 'Missing generated-media pruning candidate')
            removed_bytes += target.stat().st_size
            target.unlink()
            del media.entries[relative]
            removed_count += 1
        manifest_path = output / 'media_manifest.jsonl'
        tmp = manifest_path.with_suffix('.tmp')
        with tmp.open('w') as stream:
            for path in sorted(media.entries):
                stream.write(json.dumps(media.entries[path], ensure_ascii=False, sort_keys=True) + '\n')
        tmp.replace(manifest_path)
        stats = {'generated_at': now, 'main_frames': len(data['records']), 'main_scenes': dict(Counter(r['scene'] for r in data['records'])),
                 'main_scene_equal_summary': data['summary'], 'temporal_status': data['temporal']['status'],
                 'temporal_sequences': len(data['temporal']['sequences']),
                 'temporal_frame_references': sum(len(s['frames']) for s in data['temporal']['sequences']),
                 'controlled_status': data['controlled']['status'], 'controlled_test_views': len(data['controlled']['records']),
                 'region_status': data['region']['status'], 'media_files': len(media.entries),
                 'selected_examples': {'single': 6, 'temporal': 4, 'controlled': 3},
                 'full_metadata_counts': {'single': len(data['records']), 'temporal': len(data['temporal']['sequences']), 'controlled': len(data['controlled']['records'])},
                 'media_bytes': sum(r['bytes'] for r in media.entries.values()), 'unique_referenced_media': len(referenced),
                 'free_disk_gib': shutil.disk_usage(output).free / 2**30}
        atomic_json(output / 'summary_stats.json', stats)
        upstream = dict(old.get('upstream_sha256', {}) if old else {})
        upstream.update(SOURCES)
        # Previous receipts/indices are iteration state, not immutable upstreams.
        output_prefix = source_name(output) + '/'
        upstream = {key: value for key, value in upstream.items() if not key.startswith(output_prefix)}
        shutil.copyfile(__file__, output / 'build_review_bundle.py')
        receipt = {'schema_version': 1, 'generated_at': now, 'generator_sha256': sha(__file__),
                   'generator': 'build_review_bundle.py',
                   'data_contract_sha256': sha(output / 'data_contract.md'), 'main_bundle_sha256': main_hash,
                   'main_numeric_sha256': numeric_hash, 'examples': EXAMPLES,
                   'full_metadata_counts': stats['full_metadata_counts'], 'selected_examples': stats['selected_examples'],
                   'compact_revision': {'removed_unreferenced_generated_media': removed_count, 'removed_bytes': removed_bytes,
                                        'upstream_files_modified': False, 'full_statistics_preserved': True},
                   'main_upstream_sha256': main_sources, 'upstream_sha256': upstream,
                   'record_count': 1635, 'media_count': len(media.entries), 'media_bytes': stats['media_bytes'],
                   'media_manifest': 'media_manifest.jsonl', 'media_manifest_sha256': sha(manifest_path),
                   'index': 'page/data_index.js', 'index_sha256': sha(page / 'data_index.js'),
                   'summary_stats_sha256': sha(output / 'summary_stats.json'),
                   'supplements': {k: data[k]['status'] for k in ('temporal', 'controlled', 'region')},
                   'output_images': 'original PNG bytes, copy/reflink with distinct inode; no hardlinks or lossy detail substitutions',
                   'source_images': f'Pillow {Image.__version__}, RGB LANCZOS 1024x576; lossless PNG; source-hash deduplication',
                   'thumbnails': '256x144 PNG only for cards; all detailed comparisons use full resolution',
                   'authoritative_tables': ['dh_tau/reports/test_policies.csv', 'dh_tau/reports/candidate_scene_equal.csv', 'dh_tau/reports/test_frame_choices_and_regret.csv']}
        atomic_json(output / 'receipt.json', receipt)
        print(json.dumps({'status': 'BUNDLE_OK', 'records': len(data['records']), 'media': len(media.entries),
                          'mediaGiB': round(stats['media_bytes'] / 2**30, 3), 'indexBytes': (page / 'data_index.js').stat().st_size,
                          'supplements': receipt['supplements'], 'output': str(output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
