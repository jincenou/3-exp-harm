#!/usr/bin/env python3
"""Plot all registered instances from fully verified, frozen instance metrics.

No original images or model calls. Each missing visibility value stays NaN.
All 33 instances are included; no visual-example selection changes this set.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['input', 'GT', 'A0', 'A1', 'A2', 'A3']
COLORS = {'input': '#7c878b', 'GT': '#252525', 'A0': '#0072B2', 'A1': '#009E73', 'A2': '#E69F00', 'A3': '#CC79A7'}

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def metric_values(row, role):
    if row['status'] != 'measured':
        return [np.nan] * 5
    features = row['features'][role]
    boundary = (None if role == 'gt' else row['comparisons'][role + '_minus_gt']['boundary_gradient_mae'])
    values = [*features['mean_rgb'], features['texture_sobel_mean'], boundary]
    return [float(v) if v is not None else np.nan for v in values]

def intervals(mask):
    result = []
    start = None
    for i, active in enumerate([*mask, False]):
        if active and start is None:
            start = i
        elif not active and start is not None:
            result.append([start, i - 1])
            start = None
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=ROOT / 'reports/instances_v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/instances_v1/curves')
    parser.add_argument('--preview-complete-subset', action='store_true',
                        help='Development-only plots of independently verified complete sequences; never a full delivery')
    args = parser.parse_args()
    verification = args.results_root / 'verification.json'
    verified = json.loads(verification.read_text())
    if not args.preview_complete_subset and (verified['status'] != 'passed' or verified['total_rows'] != 61240 or len(verified['sequences']) != 4):
        raise ValueError('All four sequences must pass the independent 61,240-row audit first')
    if args.preview_complete_subset and verified['status'] not in ['passed', 'partial']:
        raise ValueError('Preview still requires an independently verified complete subset')
    args.output.mkdir(parents=True, exist_ok=False)
    receipts = []
    source_files = []
    for sequence in verified['sequences']:
        seq = sequence['sequence_id']
        source = args.results_root / seq / 'instances.jsonl'
        if sha(source) != sequence['jsonl_sha256']:
            raise ValueError(f'Instance JSONL changed after independent verification: {seq}')
        source_files.append({'path': str(source.resolve()), 'sha256': sequence['jsonl_sha256']})
        grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        with source.open() as handle:
            for line in handle:
                row = json.loads(line)
                grouped[row['instance_token']][row['reconstruction_step']][row['branch']].append(row)
        if len(grouped) != sequence['instances']:
            raise ValueError('Instance universe differs from verified inventory')
        for token, stages in sorted(grouped.items()):
            event_types = sorted({event.get('event', 'event') for branches in stages.values()
                                  for rows in branches.values() for row in rows for event in row['events']})
            event_codes = {name: f'E{i+1}' for i, name in enumerate(event_types)}
            figure, axes = plt.subplots(6, 2, figsize=(14, 16), sharex=True, sharey='row', constrained_layout=True)
            stage_receipts = []
            for column, stage in enumerate((5000, 30000)):
                branches = stages[stage]
                for rows in branches.values():
                    rows.sort(key=lambda row: row['frame_index'])
                baseline = branches['A0']
                expected_indices = list(range(sequence['frames']))
                if any([row['frame_index'] for row in rows] != expected_indices for rows in branches.values()):
                    raise ValueError('Non-complete instance trajectory')
                seconds = np.array([row['relative_time_s'] for row in baseline])
                visible = np.array([row['status'] == 'measured' for row in baseline])
                data = {'input': np.array([metric_values(row, 'input') for row in baseline]),
                        'GT': np.array([metric_values(row, 'gt') for row in baseline])}
                for method in ['A0', 'A1', 'A2', 'A3']:
                    data[method] = np.array([metric_values(row, 'output') for row in branches[method]])
                    if not np.array_equal(visible, [row['status'] == 'measured' for row in branches[method]]):
                        raise ValueError('Method visibility mismatch')
                # Exact NaN checks certify that plot lines cannot bridge zero visibility.
                for method, values in data.items():
                    limit = 4 if method == 'GT' else 5
                    if np.any(np.isfinite(values[~visible, :limit])):
                        raise ValueError('A zero-visible exposure would become a plotted measurement')
                    if not np.all(np.isfinite(values[visible, :limit])):
                        raise ValueError('A measured exposure has missing plot values')
                for row_index in range(5):
                    ax = axes[row_index, column]
                    for method in METHODS:
                        if row_index == 4 and method == 'GT':
                            continue  # No zero-error GT method is invented for boundary comparison.
                        ax.plot(seconds, data[method][:, row_index], color=COLORS[method],
                                linestyle='--' if method in ['input', 'GT'] else '-',
                                linewidth=1.2 if method in ['GT', 'A3'] else .85,
                                label=method)
                    if not visible.any():
                        ax.text(.5, .5, 'No visible exposure (N/A)', transform=ax.transAxes,
                                ha='center', va='center', fontsize=10, color='#666666')
                    ax.set_ylabel(['Mean R [0,1]', 'Mean G [0,1]', 'Mean B [0,1]',
                                   'Texture: mean Sobel magnitude', 'Boundary gradient MAE vs GT'][row_index], fontsize=9)
                    ax.grid(alpha=.18)
                area_ax = axes[5, column]
                condition_area = np.array([row['condition_visible_pixels_eval'] for row in baseline]) / 1000
                common_area = np.array([row['common_visible_pixels_eval'] for row in baseline]) / 1000
                area_ax.step(seconds, condition_area, where='post', color='#007f82', label='condition visible')
                area_ax.step(seconds, common_area, where='post', color='#747d82', linestyle=':', label='5k/30k common union')
                area_ax.set_ylabel('Support area (1,000 pixels)', fontsize=9)
                area_ax.set_xlabel('Actual elapsed time (s)', fontsize=9)
                area_ax.grid(alpha=.18)
                area_ax.legend(fontsize=7, loc='upper right')
                events = []
                ymax = max(float(condition_area.max()), float(common_area.max()), .1)
                area_ax.set_ylim(-.04 * ymax, 1.38 * ymax)
                previous_event_time = -math.inf
                event_label_level = 0
                for row in baseline:
                    if not row['events']:
                        continue
                    labels = sorted({event.get('event', 'event') for event in row['events']})
                    event_time = row['relative_time_s']
                    events.append({'frame_index': row['frame_index'], 'seconds': event_time, 'events': row['events']})
                    for ax in axes[:, column]:
                        ax.axvline(event_time, color='#b35d38', alpha=.25, linewidth=.7, linestyle=':')
                    short_labels = [event_codes[label] for label in labels]
                    if event_time - previous_event_time < .8:
                        event_label_level = (event_label_level + 1) % 3
                    else:
                        event_label_level = 0
                    previous_event_time = event_time
                    area_ax.text(event_time, ymax * (1.08 + .09 * event_label_level), '/'.join(short_labels),
                                 ha='center', va='bottom', fontsize=7, color='#934b2c', clip_on=True)
                if len(seconds) > 4:
                    for ax in axes[:, column]:
                        ax.axvspan(seconds[0], seconds[4], color='#a0a7aa', alpha=.12)
                axes[0, column].set_title(f'{stage // 1000}k reconstruction | {visible.sum()} visible / {len(visible)} exposures', fontsize=10)
                stage_receipts.append({'stage': stage, 'exposures': len(visible), 'measured': int(visible.sum()),
                    'zero_visible': int((~visible).sum()), 'zero_visible_runs_by_position': intervals((~visible).tolist()),
                    'plot_nan_rule_verified': True, 'method_order': METHODS, 'events': events})
            handles, labels = axes[0, 0].get_legend_handles_labels()
            figure.legend(handles, labels, loc='outside lower center', ncol=6, fontsize=9)
            figure.suptitle(f"{sequence['research_split']} | {sequence['scene']} | instance {token}\n"
                'All exposures retained; zero visibility breaks metric lines; grey: four-frame startup.\n'
                'GT is an appearance reference, not pixelwise asset-identity supervision. Boundary is a renderer-mask proxy.\n'
                + ('Events: ' + ' | '.join(f'{code}={name}' for name, code in event_codes.items()) if event_codes else 'No registered instance events.'),
                fontsize=10)
            destination = args.output / seq / (token + '.png')
            destination.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(destination, dpi=140, bbox_inches='tight', pad_inches=.15)
            plt.close(figure)
            receipts.append({'sequence_id': seq, 'scene': sequence['scene'], 'research_split': sequence['research_split'],
                'instance_token': token, 'file': str(destination.relative_to(args.output)), 'sha256': sha(destination),
                'event_codes': event_codes, 'stages': stage_receipts})
    if not args.preview_complete_subset and len(receipts) != 33:
        raise ValueError(f'Expected all 33 registered instances; produced {len(receipts)}')
    receipt = {'status': 'preview_complete_subset' if args.preview_complete_subset else 'passed', 'instances': len(receipts), 'source_verification_sha256': sha(verification),
        'plot_script_sha256': sha(Path(__file__)), 'source_files': source_files, 'plots': receipts,
        'matplotlib_version': matplotlib.__version__, 'numpy_version': np.__version__,
        'definitions': {'RGB': 'existing features.mean_rgb channels, [0,1]',
            'texture': 'existing features.texture_sobel_mean; contrast/blur/texture proxy, not quality rank',
            'boundary': 'existing comparisons.*_minus_gt.boundary_gradient_mae on common renderer-mask boundary',
            'area': 'condition/common mask pixels at evaluation resolution divided by 1000',
            'events': 'all original instance events in the verified JSONL',
            'N/A': 'NaN at each zero-visible exposure for every displayed metric; no interpolation or smoothing',
            'sampling': 'all verified instances in selected complete source sequences, all exposures; no instance selection, decimation, or moving average',
            'full_delivery': not args.preview_complete_subset}}
    (args.output / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    lines = ['# 实例的时序曲线', '', f"状态：{'已完成子集的开发预览，并非全量交付' if args.preview_complete_subset else '33个预注册instance全部绘制'}。本次共{len(receipts)}个instance。每图5k/30k两列分面，六行依次为R/G/B区域均值、Sobel纹理强度、相对GT的边界梯度MAE、可见面积及事件。横轴使用真实秒数；零可见处断线；灰色为前四帧启动区。", '',
             '资产与实拍GT外观不保证逐像素一致，曲线不构成身份保持监督。边界来自渲染mask，纹理受对比度与模糊共同影响；这些是描述性代理，须结合整图质量与共享GT光流TWE解读。', '',
             '| 场景 / 划分 | instance | 5k可见/全部 | 30k可见/全部 |', '| --- | --- | ---: | ---: |']
    for item in receipts:
        s5, s30 = item['stages']
        lines.append(f"| {item['scene']} / {item['research_split']} | [{item['instance_token']}]({item['file']}) | {s5['measured']}/{s5['exposures']} | {s30['measured']}/{s30['exposures']} |")
    lines += ['', f"绘图脚本SHA：`{receipt['plot_script_sha256']}`。源JSONL、逐轨迹N/A段与图像SHA均见[回执](receipt.json)。"]
    (args.output / 'README.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'status': receipt['status'], 'instances': len(receipts), 'output': str(args.output)}))

if __name__ == '__main__':
    main()
