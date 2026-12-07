"""CPU-only temporal diagnostics from complete frozen-model A/B outputs.

This is an explicitly specified classical-flow diagnostic, not a canonical video
benchmark. GT supplies motion and only past/current frames enter each pair.
Small warping residuals do not establish absence of flicker or semantic errors.
No statistic here participates in timestep selection.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import statistics

import cv2
import numpy as np
from PIL import Image

import summarize_temporal as summary

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
SIZE = (512, 288)
GRID = [50, 100, 175, 250, 350, 500, 750]
FLOW_CONFIG = dict(pyr_scale=.5, levels=5, winsize=21, iterations=5,
                   poly_n=7, poly_sigma=1.5, flags=0)
FLOW_VERSION = 'gt_farneback_residual_change_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def csv_save(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB').resize(SIZE, Image.Resampling.LANCZOS), dtype=np.float32) / 255


def flow_pair(previous, current):
    previous_gray = cv2.cvtColor(np.uint8(np.rint(previous * 255)), cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(np.uint8(np.rint(current * 255)), cv2.COLOR_RGB2GRAY)
    forward = cv2.calcOpticalFlowFarneback(previous_gray, current_gray, None, **FLOW_CONFIG)
    backward = cv2.calcOpticalFlowFarneback(current_gray, previous_gray, None, **FLOW_CONFIG)
    y, x = np.mgrid[:SIZE[1], :SIZE[0]].astype(np.float32)
    map_x, map_y = x + backward[..., 0], y + backward[..., 1]
    in_bounds = (map_x >= 0) & (map_x < SIZE[0] - 1) & (map_y >= 0) & (map_y < SIZE[1] - 1)
    forward_warped = cv2.remap(forward, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    fb_error = np.square(backward + forward_warped).sum(axis=-1)
    magnitude = np.square(backward).sum(axis=-1) + np.square(forward_warped).sum(axis=-1)
    fb_valid = in_bounds & (fb_error <= .5 + .01 * magnitude)
    gt_warped = cv2.remap(previous, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    gt_difference = current - gt_warped
    photometric_valid = fb_valid & (np.abs(gt_difference).mean(axis=-1) <= .08)
    return dict(forward=forward, backward=backward, fb_valid=fb_valid,
                photometric_valid=photometric_valid, gt_difference=gt_difference,
                fb_error_squared=fb_error)


def warp(array, backward):
    y, x = np.mgrid[:SIZE[1], :SIZE[0]].astype(np.float32)
    return cv2.remap(array, x + backward[..., 0], y + backward[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def flow_identity(split, first, second, dt_us):
    return dict(version=FLOW_VERSION, split=split, previous_id=first['exposure_id'],
                current_id=second['exposure_id'], dt_us=dt_us,
                previous_gt_sha256=first['files']['gt']['sha256'],
                current_gt_sha256=second['files']['gt']['sha256'],
                size=list(SIZE), flow=FLOW_CONFIG, cv2=cv2.__version__,
                fb_threshold='squared norm <= 0.5 + 0.01 * (backward squared norm + sampled forward squared norm)',
                photometric_subset='mean abs RGB GT warp residual <= 0.08; all values in [0,1]',
                interpolation='GT and predictions PIL RGB LANCZOS at 512x288; warp cv2 linear')


def prepare_one(task):
    split, first, second, dt_us = task
    cv2.setNumThreads(1)
    identity = flow_identity(split, first, second, dt_us)
    token = digest(identity)
    directory = ROOT / 'cache/temporal_flow' / split
    directory.mkdir(parents=True, exist_ok=True)
    arrays = directory / f'{token}.npz'
    metadata = directory / f'{token}.json'
    if metadata.exists():
        saved = read(metadata)
        if saved['identity'] != identity or not arrays.exists() or saved['npz_sha256'] != sha(arrays):
            raise RuntimeError(f'Invalid flow cache: {metadata}')
        return saved
    for frame in [first, second]:
        if sha(frame['paths']['gt']) != frame['files']['gt']['sha256']:
            raise RuntimeError(f'GT hash mismatch: {frame["exposure_id"]}')
    values = flow_pair(rgb(first['paths']['gt']), rgb(second['paths']['gt']))
    tmp = arrays.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **values)
    tmp.replace(arrays)
    result = {'identity': identity, 'token': token, 'npz': str(arrays), 'npz_sha256': sha(arrays),
              'fb_valid_fraction': float(values['fb_valid'].mean()),
              'photometric_valid_fraction': float(values['photometric_valid'].mean())}
    save(metadata, result)
    return result


def prepare(jobs):
    sequences = read(ROOT / 'audit/sequences.json')
    all_results = []
    for split in ['val', 'test']:
        manifest = {r['exposure_id']: r for r in map(json.loads, (ROOT / 'audit' / f'{split}.jsonl').read_text().splitlines())}
        pairs = {}
        for sequence in sequences['splits'][split]:
            for before, after in zip(sequence['frames'], sequence['frames'][1:]):
                first, second = manifest[before], manifest[after]
                dt = second['timestamp_us'] - first['timestamp_us']
                if dt <= 0 or first['camera'] != second['camera'] or first['scene'] != second['scene']:
                    raise RuntimeError('Invalid ordered same-camera pair')
                pairs[(before, after)] = (split, first, second, dt)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(prepare_one, pairs.values()))
        all_results.extend(results)
        print(json.dumps({'stage': 'prepare', 'split': split, 'unique_adjacent_pairs': len(results)}), flush=True)
    save(ROOT / 'cache/temporal_flow/index.json',
         {'code_sha256': sha(__file__), 'sequences_sha256': sha(ROOT / 'audit/sequences.json'),
          'identity': {'version': FLOW_VERSION, 'size': SIZE, 'cv2': cv2.__version__, 'flow': FLOW_CONFIG},
          'pairs': all_results})


def resize_mask(path):
    with Image.open(path) as image:
        raw = np.asarray(image)
        if raw.ndim == 3:
            raw = raw.max(axis=-1)
        binary = Image.fromarray((raw > 0).astype(np.float32), mode='F')
        # Area averaging followed by >0 conservatively preserves subpixel support.
        return np.asarray(binary.resize(SIZE, Image.Resampling.BOX)) > 0


def exclusion_mask(split, sample_id, metadata, review_masks):
    mapping = review_masks.get('splits', {}).get(split, {}).get(sample_id)
    if mapping is None:
        return None, 'missing_audited_mask_assignment'
    groups = mapping.get('groups', [])
    if mapping.get('edited') and not groups:
        return None, 'edited_frame_without_audited_groups'
    paths = {metadata['paths']['mask']: metadata['files']['mask']['sha256']}
    for group in groups:
        for name in ['edit_envelope', 'native_actor_alpha', 'unoccluded_asset_alpha']:
            ref = group.get('masks', {}).get(name)
            if not ref or not ref.get('path') or not ref.get('sha256'):
                return None, f'missing_{name}'
            paths[ref['path']] = ref['sha256']
    union = np.zeros(SIZE[::-1], dtype=bool)
    for path, expected_sha in paths.items():
        if sha(path) != expected_sha:
            raise RuntimeError(f'Audited mask changed: {path}')
        union |= resize_mask(path)
    # Eight pixels at half resolution correspond to sixteen model-resolution pixels.
    union = cv2.dilate(union.astype(np.uint8), np.ones((17, 17), dtype=np.uint8)) > 0
    return union, 'outside_union_visible_asset_native_actor_unoccluded_asset_edit_envelope_dilated_8px'


def masked_mean(array, mask):
    if not mask.any():
        return None
    return float(array[mask].mean())


def pair_metrics(previous, current, values, masks, dt_seconds):
    delta = current - warp(previous, values['backward'])
    residual_change = delta - values['gt_difference']
    result = []
    for name, mask in masks.items():
        if mask is None:
            result.append({'region': name, 'pixels': 0, 'available': False})
            continue
        count = int(mask.sum())
        item = {'region': name, 'pixels': count, 'available': count > 0,
                'fraction_of_frame': float(mask.mean())}
        for label, array in [('pred_warp_l1', np.abs(delta).mean(axis=-1)),
                             ('gt_warp_l1', np.abs(values['gt_difference']).mean(axis=-1)),
                             ('residual_change_l1', np.abs(residual_change).mean(axis=-1))]:
            item[label] = masked_mean(array, mask)
        item['residual_change_l1_per_second'] = (item['residual_change_l1'] / dt_seconds
                                                  if item['residual_change_l1'] is not None else None)
        result.append(item)
    return result


def group_means(rows, keys, metrics):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    result = []
    for key, values in sorted(groups.items(), key=lambda item: str(item[0])):
        entry = dict(zip(keys, key))
        entry['count'] = len(values)
        for metric in metrics:
            numbers = [r[metric] for r in values if r.get(metric) is not None]
            entry[metric] = statistics.mean(numbers) if numbers else None
            entry[metric + '_coverage'] = len(numbers)
        result.append(entry)
    return result


def report(split):
    cv2.setNumThreads(1)
    out = ROOT / 'reports/temporal_diagnostics' / split
    out.mkdir(parents=True, exist_ok=True)
    sequences = read(ROOT / 'audit/sequences.json')
    # Reuse the complete identity/checksum/coverage audit; no model imports.
    data, coverage = summary.load_split(split, sequences)
    manifest = {r['exposure_id']: r for r in map(json.loads, (ROOT / 'audit' / f'{split}.jsonl').read_text().splitlines())}
    flow_index = read(ROOT / 'cache/temporal_flow/index.json')
    if flow_index['sequences_sha256'] != sha(ROOT / 'audit/sequences.json'):
        raise RuntimeError('Flow cache sequence manifest changed')
    flow_lookup = {(r['identity']['previous_id'], r['identity']['current_id']): r
                   for r in flow_index['pairs'] if r['identity']['split'] == split}
    masks_path = ROOT / 'audit/review_masks.json'
    if not masks_path.exists():
        raise RuntimeError('Audited edit support required before reporting background-restricted flow')
    review_masks = read(masks_path)
    lookup = {(protocol, tau): {(r['sequence_id'], r['id']): r for r in rows}
              for (protocol, tau), rows in data.items()}
    frame_rows, clip_rows, warp_rows, mask_coverage = [], [], [], []
    for sequence in sequences['splits'][split]:
        masks = {}
        for sample_id in sequence['frames']:
            masks[sample_id], reason = exclusion_mask(split, sample_id, manifest[sample_id], review_masks)
            mask_coverage.append({'sequence_id': sequence['sequence_id'], 'id': sample_id,
                                  'available': masks[sample_id] is not None, 'definition_or_reason': reason,
                                  'excluded_fraction': float(masks[sample_id].mean()) if masks[sample_id] is not None else None})
        for tau in GRID:
            per_clip = []
            for index, sample_id in enumerate(sequence['frames']):
                a = lookup[('A', tau)][(sequence['sequence_id'], sample_id)]
                b = lookup[('B', tau)][(sequence['sequence_id'], sample_id)]
                baseline = lookup[('B', 250)][(sequence['sequence_id'], sample_id)]
                entry = {'split': split, 'sequence_id': sequence['sequence_id'], 'scene': sequence['scene'],
                         'camera': sequence['camera'], 'id': sample_id, 'tau': tau, 'frame_index': index + 1,
                         'history_frames': b['history_frames'],
                         'elapsed_seconds': (manifest[sample_id]['timestamp_us'] - manifest[sequence['frames'][0]]['timestamp_us']) / 1e6,
                         **{k: b[k] for k in ['lpips', 'psnr', 'ssim']},
                         'lpips_gain_vs_B250': baseline['lpips'] - b['lpips'],
                         'B_minus_A_lpips': b['lpips'] - a['lpips']}
                frame_rows.append(entry)
                per_clip.append(entry)
            for stage in ['all', 'first_four', 'fifth_and_later']:
                selected = [r for r in per_clip if stage == 'all' or
                            (stage == 'first_four' and r['frame_index'] <= 4) or
                            (stage == 'fifth_and_later' and r['frame_index'] >= 5)]
                clip_rows.append({'split': split, 'sequence_id': sequence['sequence_id'], 'scene': sequence['scene'],
                                  'camera': sequence['camera'], 'tau': tau, 'stage': stage, 'frames': len(selected),
                                  'duration_seconds': per_clip[-1]['elapsed_seconds'],
                                  **{k: statistics.mean(r[k] for r in selected) for k in
                                     ['lpips', 'psnr', 'ssim', 'lpips_gain_vs_B250', 'B_minus_A_lpips']}})
        for current_index, (before, after) in enumerate(zip(sequence['frames'], sequence['frames'][1:]), start=2):
            record = flow_lookup[(before, after)]
            dt_us = manifest[after]['timestamp_us'] - manifest[before]['timestamp_us']
            if record['identity'] != flow_identity(split, manifest[before], manifest[after], dt_us):
                raise RuntimeError('Flow identity differs from requested exposure pair')
            if sha(record['npz']) != record['npz_sha256']:
                raise RuntimeError('Flow cache checksum mismatch')
            with np.load(record['npz'], allow_pickle=False) as arrays:
                values = {k: arrays[k] for k in arrays.files}
            strict = None
            if masks[before] is not None and masks[after] is not None:
                previous_excluded = warp(masks[before].astype(np.float32), values['backward']) > 0
                strict = values['fb_valid'] & ~masks[after] & ~previous_excluded
            evaluation_masks = {'flow_valid_all': values['fb_valid'],
                                'flow_valid_photometric': values['photometric_valid'],
                                'outside_audited_edit_support': strict}
            base = {'split': split, 'sequence_id': sequence['sequence_id'], 'scene': sequence['scene'],
                    'camera': sequence['camera'], 'previous_id': before, 'current_id': after,
                    'current_frame_index': current_index, 'current_has_history': current_index >= 5,
                    'dt_us': dt_us, 'flow_cache_sha256': record['npz_sha256']}
            source_metrics = pair_metrics(rgb(manifest[before]['paths']['input']), rgb(manifest[after]['paths']['input']),
                                          values, evaluation_masks, dt_us / 1e6)
            warp_rows.extend({**base, 'method': 'input', 'tau': None, **r} for r in source_metrics)
            for tau in GRID:
                directory = summary.directory(split, 'B', tau, sequences['dataset_version'], sequence)
                measured = pair_metrics(rgb(directory / 'images' / f'{before}.png'),
                                        rgb(directory / 'images' / f'{after}.png'), values, evaluation_masks, dt_us / 1e6)
                warp_rows.extend({**base, 'method': 'B', 'tau': tau, **r} for r in measured)
        print(json.dumps({'stage': 'report', 'split': split, 'sequence': sequence['sequence_id']}), flush=True)
    profile_metrics = ['lpips', 'psnr', 'ssim', 'lpips_gain_vs_B250', 'B_minus_A_lpips']
    scene_profiles = group_means(frame_rows, ['split', 'scene', 'tau', 'frame_index'], profile_metrics)
    profiles = group_means(scene_profiles, ['split', 'tau', 'frame_index'], profile_metrics)
    warp_metrics = ['pred_warp_l1', 'gt_warp_l1', 'residual_change_l1', 'residual_change_l1_per_second', 'fraction_of_frame']
    warp_clips = group_means(warp_rows, ['split', 'scene', 'sequence_id', 'method', 'tau', 'region', 'current_has_history'], warp_metrics)
    warp_scenes = group_means(warp_clips, ['split', 'scene', 'method', 'tau', 'region', 'current_has_history'], warp_metrics)
    warp_macro = group_means(warp_scenes, ['split', 'method', 'tau', 'region', 'current_has_history'], warp_metrics)
    clip_scenes = group_means(clip_rows, ['split', 'scene', 'tau', 'stage'], profile_metrics)
    clip_macro = group_means(clip_scenes, ['split', 'tau', 'stage'], profile_metrics)
    for name, rows in [('B_per_frame', frame_rows), ('B_per_clip', clip_rows), ('B_clip_per_scene', clip_scenes),
                       ('B_clip_scene_equal', clip_macro), ('frame_index_profiles', profiles),
                       ('frame_index_profiles_per_scene', scene_profiles), ('warping_per_pair', warp_rows),
                       ('warping_per_clip', warp_clips), ('warping_per_scene', warp_scenes),
                       ('warping_scene_equal', warp_macro), ('mask_coverage', mask_coverage)]:
        csv_save(out / f'{name}.csv', rows)
    metadata = {'status': 'complete', 'split': split, 'diagnostic_only': True, 'used_for_tau_selection': False,
                'code_sha256': sha(__file__), 'sequence_sha256': sha(ROOT / 'audit/sequences.json'),
                'flow_index_sha256': sha(ROOT / 'cache/temporal_flow/index.json'),
                'review_masks_sha256': sha(masks_path), 'full_A_B_coverage': coverage,
                'unique_pair_count': len({(r['previous_id'], r['current_id']) for r in warp_rows}),
                'pair_reference_count': sum(len(s['frames']) - 1 for s in sequences['splits'][split]),
                'sequence_count': len(sequences['splits'][split]), 'flow_resolution': SIZE,
                'definition': 'mean abs[(P_t-W(P_t-1))-(G_t-W(G_t-1))] over RGB and stated valid pixels',
                'warping_aggregation': 'pair mean within clip, clip mean within scene, scene equal mean',
                'spatial_clip_aggregation': 'frame mean within complete B clip, clip mean within scene, scene equal mean',
                'profile_aggregation': 'sequence frame references within scene, then scene equal; coverage varies at later indices',
                'interpretation': ['Classical GT flow is approximate and can fail despite forward-backward consistency.',
                                   'GT motion may not match inserted assets; outside audited edit-support mask reduces this confound without proving unchanged background.',
                                   'Residual change measures change in GT-relative error after motion compensation. Low values can hide persistent bias, oversmoothing, or semantic errors.',
                                   'Raw prediction and GT warp errors are separately reported, not interpreted alone as flicker.',
                                   'Per-second normalization is descriptive and cadence-dependent; exposure dt is recorded.',
                                   'Saved uint8 predictions and half-resolution diagnostics differ from main FP32 pre-quantization spatial metrics.',
                                   'B-minus-A controls current tau while changing history policy; differences may be beneficial or harmful and are not automatically accumulating error.',
                                   'Only 5-7 frame clips are available, so long-horizon error accumulation cannot be inferred.']}
    write_note(out, metadata)
    make_profiles(out, profiles, warp_macro)
    save(out / 'complete.json', metadata)


def write_note(out, metadata):
    lines = ['# 时序补充诊断', '',
             '本目录复用完整 A/B 轨迹的 PNG 和逐帧指标，无新增扩散前向，也不参与时间步选择。', '',
             '`B_per_clip.csv` 对每条完整 B 轨迹分别报告全片、前四帧及第五帧后的 LPIPS/PSNR/SSIM。`frame_index_profiles.csv` 报告随帧位置变化的误差，以及同一 τ 下 B−A 的 LPIPS 差；后续帧的片段覆盖数不同，不直接将曲线趋势解释为因果性的误差累计。', '',
             '光流采用 GT 的双向 OpenCV Farneback，512×288，真实曝光间隔。先剔除越界及前后向不一致位置，再分别报告全有效区、GT 光度一致子集及保守编辑支持区域之外。编辑排除区域并集包括可见资产、原始对象、无遮挡资产和编辑 envelope，并向外扩张。', '',
             '残差变化定义：`mean(abs((P_t − warp(P_t−1)) − (GT_t − warp(GT_t−1))))`。同步保留预测原始 warping error 和 GT 原始 warping error，使光流误差、真实亮度变化与预测变化可对照。', '',
             '该数值是明确实现的经典光流诊断，并非统一视频质量基准。数值低不能证明没有闪烁，也可能来自持续偏差、过度平滑或错误语义。GT 运动不一定对应插入资产；编辑区域之外也不等于已确认正确背景。', '',
             '所有 warping 指标由相邻帧内像素平均，再按片段、场景平均，最终场景等权。短片段只有 5–7 帧，无法据此判断长时间滚动稳定性。', '',
             f"本集合包含 {metadata['sequence_count']} 个片段、{metadata['pair_reference_count']} 个相邻帧引用、{metadata['unique_pair_count']} 个唯一相邻曝光对。完整来源和定义见 `complete.json`。", '']
    (out / '时序诊断说明.md').write_text('\n'.join(lines))


def make_profiles(out, profiles, warp_macro):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for tau in GRID:
        rows = sorted([r for r in profiles if r['tau'] == tau], key=lambda r: r['frame_index'])
        for ax, metric in zip(axes[:2], ['lpips', 'B_minus_A_lpips']):
            ax.plot([r['frame_index'] for r in rows], [r[metric] for r in rows], marker='o', label=str(tau))
    axes[0].set(title='B spatial error by frame index', xlabel='1-based frame index', ylabel='LPIPS')
    axes[1].set(title='Effect of independent vs fixed history', xlabel='1-based frame index', ylabel='LPIPS(B) - LPIPS(A)')
    for region in ['flow_valid_all', 'outside_audited_edit_support']:
        rows = sorted([r for r in warp_macro if r['method'] == 'B' and r['region'] == region and r['current_has_history']], key=lambda r: r['tau'])
        axes[2].plot([r['tau'] for r in rows], [r['residual_change_l1'] for r in rows], marker='o', label=region)
    axes[2].set(title='GT-motion residual-change diagnostic', xlabel='tau', ylabel='RGB residual-change L1')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'temporal_diagnostics.png', dpi=180)
    fig.savefig(out / 'temporal_diagnostics.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--split', choices=['val', 'test', 'both'], default='both')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if not (args.prepare or args.report) or args.jobs < 1:
        parser.error('Choose --prepare and/or --report, with positive --jobs')
    if args.prepare:
        prepare(args.jobs)
    if args.report:
        for split in ['val', 'test'] if args.split == 'both' else [args.split]:
            report(split)


if __name__ == '__main__':
    main()
