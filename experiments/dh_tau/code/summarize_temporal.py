"""Validate full temporal coverage, lock validation choices, and report A/B separately.

Run --select-only after validation rollouts and before interpreting test results.
Full reports require both splits and a previously locked temporal selection.
Only A supports frame-wise GT oracle selection; B is kept as intact trajectories.
"""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
GRID = [50, 100, 175, 250, 350, 500, 750]
METRICS = ['lpips', 'psnr', 'ssim', 'asset_lpips', 'asset_psnr', 'asset_ssim',
           'input_lpips', 'input_psnr', 'input_ssim']
HASH_CACHE = {}


def sha(path):
    path = Path(path)
    stat = path.stat()
    key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key not in HASH_CACHE:
        with path.open('rb') as f:
            HASH_CACHE[key] = hashlib.file_digest(f, 'sha256').hexdigest()
    return HASH_CACHE[key]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def directory(split, protocol, tau, version, sequence):
    return (ROOT / 'runs/temporal' / split / protocol / f'tau_{tau}' / sequence['scene']
            / sequence['camera'] / version / sequence['sequence_id'])


def identity_keys(split):
    return {'manifest_sha256': sha(ROOT / 'audit' / f'{split}.jsonl'),
            'sequences_sha256': sha(ROOT / 'audit/sequences.json'),
            'core_sha256': sha(ROOT / 'code/core.py'),
            'temporal_sha256': sha(ROOT / 'code/temporal.py'),
            'protocol_sha256': sha(ROOT / 'audit/protocol.json')}


def load_split(split, sequence_manifest):
    result = {}
    coverage = []
    missing = []
    version = sequence_manifest['dataset_version']
    sequences = sequence_manifest['splits'][split]
    expected = sum(len(s['frames']) for s in sequences)
    for protocol in ['A', 'B']:
        for tau in GRID:
            candidate = []
            complete_sequences = 0
            for sequence in sequences:
                path = directory(split, protocol, tau, version, sequence)
                if not (path / 'complete.json').exists():
                    missing.append(str(path / 'complete.json'))
                    continue
                identity = read_json(path / 'identity.json')
                for key, value in identity_keys(split).items():
                    if identity.get(key) != value:
                        raise RuntimeError(f'Temporal identity mismatch {key}: {path}')
                if identity.get('engineering_only') or identity['frames'] != sequence['frames']:
                    raise RuntimeError(f'Wrong temporal coverage or smoke artifact: {path}')
                if identity.get('protocol') != protocol or identity.get('tau') != tau:
                    raise RuntimeError(f'Wrong temporal strategy: {path}')
                identity_hash = digest(identity)
                complete = read_json(path / 'complete.json')
                if complete['identity_sha256'] != identity_hash:
                    raise RuntimeError(f'Completion identity mismatch: {path}')
                records = []
                for index, sample_id in enumerate(sequence['frames']):
                    record = read_json(path / 'rows' / f'{sample_id}.json')
                    image = path / 'images' / f'{sample_id}.png'
                    if (record['identity_sha256'] != identity_hash or record['id'] != sample_id
                            or record['sequence_id'] != sequence['sequence_id'] or record['frame_index'] != index):
                        raise RuntimeError(f'Wrong frame metadata: {path}, {sample_id}')
                    if record['dit_calls'] != 1 or record['history_frames'] != (4 if index >= 4 else 0):
                        raise RuntimeError(f'Wrong temporal invocation: {path}, {sample_id}')
                    if sha(image) != record['image_sha256']:
                        raise RuntimeError(f'Temporal PNG checksum mismatch: {image}')
                    records.append(record)
                if len(records) != complete['frames'] or digest(records) != complete['records_sha256']:
                    raise RuntimeError(f'Completion records checksum mismatch: {path}')
                candidate.extend(records)
                complete_sequences += 1
            result[(protocol, tau)] = candidate
            coverage.append({'split': split, 'protocol': protocol, 'tau': tau,
                             'sequences': complete_sequences, 'expected_sequences': len(sequences),
                             'frame_references': len(candidate), 'expected_frame_references': expected,
                             'fifth_and_later': sum(r['frame_index'] >= 4 for r in candidate),
                             'unique_exposures': len({r['id'] for r in candidate})})
    save_json(ROOT / 'reports/temporal' / f'{split}_coverage.json', {'coverage': coverage, 'missing': missing})
    if missing:
        raise RuntimeError(f'{split}: {len(missing)} incomplete temporal sequences; see reports/temporal/{split}_coverage.json')
    return result, coverage


def stage_rows(rows, stage):
    if stage == 'fifth_and_later':
        selected = [r for r in rows if r['frame_index'] >= 4]
        if len(selected) != len({r['id'] for r in selected}):
            raise RuntimeError('Full-history exposures repeat; revise aggregation explicitly')
        return selected
    if stage == 'first_four':
        selected = {}
        for row in rows:
            if row['frame_index'] < 4:
                if row['id'] in selected and any(row.get(k) != selected[row['id']].get(k) for k in METRICS):
                    raise RuntimeError('Duplicate no-history exposure differs')
                selected[row['id']] = row
        return list(selected.values())
    return rows


def aggregate(rows):
    scenes = []
    for scene in sorted({r['scene'] for r in rows}):
        subset = [r for r in rows if r['scene'] == scene]
        result = {'scene': scene, 'frames': len(subset)}
        for key in METRICS:
            values = [r[key] for r in subset if r.get(key) is not None]
            result[key] = statistics.mean(values) if values else None
        scenes.append(result)
    macro = {key: statistics.mean([r[key] for r in scenes if r[key] is not None])
             if any(r[key] is not None for r in scenes) else None for key in METRICS}
    return macro, scenes


def lock_selection(val):
    path = ROOT / 'audit/temporal_selection.json'
    test_root = ROOT / 'runs/temporal/test'
    if not path.exists() and test_root.exists() and any(test_root.rglob('*.json')):
        raise RuntimeError('Cannot initially lock temporal choices after test artifacts exist')
    table = {}
    choices = {}
    for protocol in ['A', 'B']:
        table[protocol] = {str(tau): aggregate(stage_rows(val[(protocol, tau)], 'fifth_and_later'))[0]
                           for tau in GRID}
        choices[protocol] = min(GRID, key=lambda tau: (table[protocol][str(tau)]['lpips'], GRID.index(tau)))
    selection = {'status': 'locked', 'grid': GRID,
                 'rule': 'Minimize validation fifth-and-later full-image LPIPS scene-equal mean; ties use listed grid order',
                 'scope': 'Separate choices for fixed-history A and intact-rollout B; no test GT used',
                 'identity': identity_keys('val'), 'summary_code_sha256': sha(__file__),
                 'tau_by_protocol': choices, 'validation': table}
    if path.exists() and read_json(path) != selection:
        raise RuntimeError('Existing temporal selection differs; preserve and investigate instead of overwriting')
    save_json(path, selection)
    return selection


def assert_parity(data, split):
    a = {(r['sequence_id'], r['id']): r for r in data[('A', 250)]}
    b = {(r['sequence_id'], r['id']): r for r in data[('B', 250)]}
    if a.keys() != b.keys():
        raise RuntimeError('A250 and B250 coverage differs')
    max_difference = {key: 0.0 for key in METRICS}
    for key in a:
        if a[key]['image_sha256'] != b[key]['image_sha256']:
            raise RuntimeError(f'A250/B250 PNG differs: {split} {key}')
        for metric in METRICS:
            if a[key].get(metric) is not None and b[key].get(metric) is not None:
                max_difference[metric] = max(max_difference[metric], abs(a[key][metric] - b[key][metric]))
    if any(max_difference.values()):
        raise RuntimeError(f'A250/B250 metrics differ: {split} {max_difference}')
    return {'split': split, 'frame_references': len(a), 'exact_png_match': True,
            'metric_max_abs_difference': max_difference}


def fixed_table(data, selection):
    rows = []
    scene_rows = []
    oracle_choices = []
    for protocol in ['A', 'B']:
        baseline_rows = stage_rows(data[(protocol, 250)], 'fifth_and_later')
        global_rows = stage_rows(data[(protocol, selection['tau_by_protocol'][protocol])], 'fifth_and_later')
        options = [('default_250', 250, baseline_rows),
                   ('validation_global', selection['tau_by_protocol'][protocol], global_rows)]
        if protocol == 'A':
            lookup = {tau: {(r['sequence_id'], r['id']): r
                            for r in stage_rows(data[(protocol, tau)], 'fifth_and_later')} for tau in GRID}
            oracle = []
            for record in baseline_rows:
                key = (record['sequence_id'], record['id'])
                tau = min(GRID, key=lambda t: (lookup[t][key]['lpips'], GRID.index(t)))
                oracle.append(lookup[tau][key])
                oracle_choices.append({'sequence_id': key[0], 'id': key[1], 'scene': record['scene'],
                                       'best_tau': tau, 'default_lpips': record['lpips'],
                                       'global_lpips': lookup[selection['tau_by_protocol']['A']][key]['lpips'],
                                       'oracle_lpips': lookup[tau][key]['lpips']})
            options.append(('frame_GT_oracle', 'per_frame', oracle))
        reference, reference_scenes = aggregate(baseline_rows)
        global_macro, global_scenes = aggregate(global_rows)
        reference_scenes = {r['scene']: r for r in reference_scenes}
        global_scenes = {r['scene']: r for r in global_scenes}
        for label, tau, sample_rows in options:
            macro, scenes = aggregate(sample_rows)
            rows.append({'protocol': protocol, 'strategy': label, 'tau': tau, 'frames': len(sample_rows),
                         **macro, 'lpips_gain_vs_250': reference['lpips'] - macro['lpips'],
                         'lpips_relative_gain_vs_250': (reference['lpips'] - macro['lpips']) / reference['lpips'],
                         'lpips_gain_vs_global': global_macro['lpips'] - macro['lpips']})
            for scene in scenes:
                base = reference_scenes[scene['scene']]['lpips']
                scene_rows.append({'protocol': protocol, 'strategy': label, 'tau': tau, **scene,
                                   'lpips_gain_vs_250': base - scene['lpips'],
                                   'lpips_relative_gain_vs_250': (base - scene['lpips']) / base,
                                   'lpips_gain_vs_global': global_scenes[scene['scene']]['lpips'] - scene['lpips']})
    return rows, scene_rows, oracle_choices


def make_figures(curves, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for row_index, split in enumerate(['val', 'test']):
        for col_index, metric in enumerate(['lpips', 'psnr', 'ssim']):
            ax = axes[row_index, col_index]
            for protocol in ['A', 'B']:
                entries = [r for r in curves if r['split'] == split and r['protocol'] == protocol
                           and r['stage'] == 'fifth_and_later']
                ax.plot([r['tau'] for r in entries], [r[metric] for r in entries], marker='o', label=protocol)
            ax.set(title=f'{split}: {metric.upper()}, frames >= 5', xlabel='tau', ylabel=metric.upper())
            ax.grid(alpha=.25)
            ax.legend(title='History protocol')
    fig.tight_layout()
    fig.savefig(out / 'temporal_tau_curves.png', dpi=180)
    fig.savefig(out / 'temporal_tau_curves.pdf')
    plt.close(fig)


def make_rollout_gifs(sequence_manifest, out):
    from PIL import Image, ImageDraw
    split = 'test'
    metadata = {r['exposure_id']: r for r in map(json.loads, (ROOT / 'audit/test.jsonl').read_text().splitlines())}
    sequences = sequence_manifest['splits'][split]
    selected = []
    for scene in sorted({s['scene'] for s in sequences}):
        candidates = [s for s in sequences if s['scene'] == scene]
        selected.append(min(candidates, key=lambda s: (s['camera'] != 'CAM_FRONT', s['camera'], s['timestamp_us'][0], s['sequence_id'])))
    policy = {'rule': 'One clip per test scene; prefer CAM_FRONT, then camera, earliest timestamp, sequence ID; no metric-based selection',
              'render': '3x3 panels: input, GT, and seven complete independent B rollouts; actual exposure time deltas',
              'sequences': []}
    gif_root = out / 'rollouts_B'
    gif_root.mkdir(exist_ok=True)
    for sequence in selected:
        panels = []
        for index, sample_id in enumerate(sequence['frames']):
            canvas = Image.new('RGB', (1152, 738), 'white')
            draw = ImageDraw.Draw(canvas)
            sources = [('Input', Path(metadata[sample_id]['paths']['input'])), ('GT', Path(metadata[sample_id]['paths']['gt']))]
            sources += [(f'B tau={tau}', directory(split, 'B', tau, sequence_manifest['dataset_version'], sequence) / 'images' / f'{sample_id}.png') for tau in GRID]
            for cell, (label, path) in enumerate(sources):
                x, y = (cell % 3) * 384, (cell // 3) * 246
                with Image.open(path) as im:
                    canvas.paste(im.convert('RGB').resize((384, 216), Image.Resampling.LANCZOS), (x, y + 30))
                draw.text((x + 6, y + 6), f'{label} | frame {index + 1} | {sequence["camera"]}', fill='black')
            panels.append(canvas)
        times = sequence['timestamp_us']
        durations = [max(20, round((b - a) / 1000)) for a, b in zip(times, times[1:])]
        durations.append(round(statistics.median(durations)))
        name = f'{sequence["scene"]}_{sequence["camera"]}.gif'
        panels[0].save(gif_root / name, save_all=True, append_images=panels[1:], loop=0,
                       duration=durations, optimize=False)
        policy['sequences'].append({'scene': sequence['scene'], 'sequence_id': sequence['sequence_id'],
                                    'frames': len(panels), 'timestamps_us': times, 'display_duration_ms': durations,
                                    'gif': str(gif_root / name), 'final_frame_duration': 'median observed interval'})
    save_json(gif_root / 'provenance.json', policy)


def markdown_report(selection, tables, coverage, parity, out):
    lines = ['# 固定历史与独立滚动时间步实验', '',
             'A 固定使用 τ=250 轨迹产生的四张历史输出，隔离当前时间条件；B 各时间步只读取自己过去的输出，评价完整固定策略。两者均采用本地 LANCZOS、1024×576、BF16、单次 DiT。', '',
             '前四帧没有历史；以下策略比较只使用第五帧及以后。第一至四帧按唯一曝光统计，避免窗口重叠重复加权。所有帧合并表按序列内帧引用统计。', '',
             '与官方 CLI 的差异：本实验沿用本地 B0 的 LANCZOS，并在模型分辨率四舍五入保存 PNG 后重读历史；官方 CLI 使用 BILINEAR、截断量化及原图尺寸回存。', '',
             f"验证集场景等权 LPIPS 选出的时间步：A={selection['tau_by_protocol']['A']}；B={selection['tau_by_protocol']['B']}。", '',
             '| 协议 | 策略 | τ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | LPIPS 改善 vs 250 | 改善 vs 全局 |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for row in tables:
        lines.append(f"| {row['protocol']} | {row['strategy']} | {row['tau']} | {row['lpips']:.6f} | {row['psnr']:.4f} | {row['ssim']:.6f} | {row['lpips_gain_vs_250']:.6f} | {row['lpips_gain_vs_global']:.6f} |")
    lines += ['', 'A 的逐帧最优值使用 GT 事后选择，仅表示当前候选网格和固定历史下的上限。B 未把不同时间步的轨迹逐帧拼接，也不报告这种拼接的可实现成绩。', '',
              '覆盖与逐场景差值见 `coverage.json`、`test_strategies_per_scene.csv`；完整曲线见 `curves.csv` 与 `temporal_tau_curves.pdf`。A250 与 B250 的 PNG 和评估数值均逐帧验证一致，证据见 `A250_B250_parity.json`。', '',
              '测试仅有 4 个独立场景。帧与相机片段不作为额外独立场景用于显著性推断。时序样本覆盖较小，应结合完整单帧实验判断输入自适应选择的收益。', '',
              '固定样例动画位于 `rollouts_B/`：每个格子来自对应时间步的完整独立轨迹，曝光间隔按实际时间戳显示；不将 A 或 oracle 拼接结果包装为部署视频。', '']
    (out / '时序实验报告.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--select-only', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'reports/temporal'
    out.mkdir(parents=True, exist_ok=True)
    sequence_manifest = read_json(ROOT / 'audit/sequences.json')
    val, val_coverage = load_split('val', sequence_manifest)
    if args.select_only:
        selection = lock_selection(val)
        print(json.dumps(selection, ensure_ascii=False), flush=True)
        return
    selection_path = ROOT / 'audit/temporal_selection.json'
    if not selection_path.exists():
        raise RuntimeError('First run --select-only using validation only to lock temporal choices')
    selection = lock_selection(val)
    test, test_coverage = load_split('test', sequence_manifest)
    curves, scene_curves, all_rows = [], [], []
    parity = []
    for split, data in [('val', val), ('test', test)]:
        parity.append(assert_parity(data, split))
        for (protocol, tau), rows in data.items():
            all_rows.extend({'split': split, **r} for r in rows)
            for stage in ['all', 'first_four', 'fifth_and_later']:
                selected = stage_rows(rows, stage)
                macro, scenes = aggregate(selected)
                prefix = {'split': split, 'protocol': protocol, 'tau': tau, 'stage': stage}
                curves.append({**prefix, 'frames': len(selected), 'scenes': len(scenes), **macro})
                scene_curves.extend({**prefix, **r} for r in scenes)
    strategies, strategy_scenes, oracle_choices = fixed_table(test, selection)
    write_csv(out / 'per_image.csv', all_rows)
    write_csv(out / 'curves.csv', curves)
    write_csv(out / 'per_scene.csv', scene_curves)
    write_csv(out / 'test_strategies.csv', strategies)
    write_csv(out / 'test_strategies_per_scene.csv', strategy_scenes)
    write_csv(out / 'A_test_oracle_choices.csv', oracle_choices)
    save_json(out / 'coverage.json', val_coverage + test_coverage)
    save_json(out / 'A250_B250_parity.json', parity)
    save_json(out / 'summary.json', {'selection': selection, 'test_strategies': strategies,
                                    'test_scene_strategies': strategy_scenes,
                                    'all_candidates_complete': True, 'B_frame_oracle_reported': False})
    make_figures(curves, out)
    make_rollout_gifs(sequence_manifest, out)
    markdown_report(selection, strategies, val_coverage + test_coverage, parity, out)
    save_json(out / 'complete.json', {'status': 'complete', 'code_sha256': sha(__file__),
                                     'summary_sha256': sha(out / 'summary.json'),
                                     'frame_records': len(all_rows)})
    print(json.dumps({'status': 'complete', 'report': str(out / '时序实验报告.md'),
                      'test_strategies': strategies}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
