"""Validation-locked matched-content reconstruction checkpoint diagnostic."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics

import controlled as worker

ROOT = worker.ROOT
GRID = worker.GRID
VERSIONS = worker.VERSIONS
METRICS = ['lpips', 'psnr', 'ssim', 'input_lpips', 'input_psnr', 'input_ssim']


def csv_save(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    scenes = []
    for scene in sorted({r['scene'] for r in rows}):
        part = [r for r in rows if r['scene'] == scene]
        scenes.append({'scene': scene, 'frames': len(part),
                       **{k: statistics.mean(r[k] for r in part) for k in METRICS}})
    if not scenes:
        raise ValueError('Cannot aggregate empty controlled cohort')
    return {k: statistics.mean(r[k] for r in scenes) for k in METRICS}, scenes


def load_split(split):
    manifest, plan = worker.load_manifest()
    samples = [r for r in manifest if r['split'] == split]
    originals = {r['exposure_id']: r for r in map(json.loads, (ROOT / 'audit' / f'{split}.jsonl').read_text().splitlines())}
    table = {version: {tau: {} for tau in GRID} for version in VERSIONS}
    sources = []
    for record in samples:
        worker.verify_sources(record, originals)
        for tau in GRID:
            nominal, nominal_image = worker.verify_nominal(record, tau)
            low, low_image = worker.verify_controlled(record, tau)
            table['production'][tau][record['id']] = nominal
            table['step5000'][tau][record['id']] = low
            sources.append({'id': record['id'], 'tau': tau,
                            'nominal_row': worker.digest(nominal), 'step5000_row': worker.digest(low)})
    expected_ids = {r['id'] for r in samples}
    for tau in GRID:
        actual_ids = {p.stem for p in (worker.output_dir(split, tau) / 'rows').glob('*.json')}
        if actual_ids != expected_ids:
            raise RuntimeError(f'Controlled {split} tau {tau} has unexpected/missing rows')
    for version in VERSIONS:
        for sample in samples:
            for metric in ['input_lpips', 'input_psnr', 'input_ssim']:
                values = [table[version][tau][sample['id']][metric] for tau in GRID]
                if max(values) - min(values) > 1e-6:
                    raise RuntimeError('Input metrics changed with tau')
    return samples, table, worker.digest(sources), plan


def curve_table(table):
    return {version: {str(tau): aggregate(list(table[version][tau].values()))[0]
                      for tau in GRID} for version in VERSIONS}


def selection_payload(table, source_hash):
    main = worker.read(ROOT / 'audit/selection.json')
    if main['candidate_grid'] != GRID or main['protocol'] != 'single_history0':
        raise RuntimeError('Main selection grid/protocol mismatch')
    curves = curve_table(table)
    pooled = {str(tau): {metric: statistics.mean(curves[version][str(tau)][metric] for version in VERSIONS)
                        for metric in METRICS} for tau in GRID}
    stagewise = {version: min(GRID, key=lambda tau: (curves[version][str(tau)]['lpips'], tau))
                 for version in VERSIONS}
    global_tau = min(GRID, key=lambda tau: (pooled[str(tau)]['lpips'], tau))
    return {'status': 'locked', 'grid': GRID, 'identity': worker.selection_provenance(),
            'main_global_tau': main['global_tau'], 'controlled_global_tau': global_tau,
            'tau_by_stage': stagewise, 'val_source_rows_sha256': source_hash,
            'validation_curves': curves, 'pooled_validation_curve': pooled,
            'selection_rule': '32 matched validation views only; mean over scenes within version, then equally over two versions; smaller tau breaks exact ties',
            'stagewise_rule': 'Separate scene-equal validation LPIPS minima for known production and step5000 checkpoint versions',
            'test_information': 'No controlled test metrics used to select thresholds or timesteps; test oracle remains posthoc',
            'stagewise_inference_known': True,
            'stagewise_scope': 'Known rendering checkpoint version is available; this is not a learned input quality selector'}


def lock_selection(table, source_hash):
    path = ROOT / 'audit/controlled_selection.json'
    if not path.exists() and any((ROOT / 'runs/controlled/step5000/test').rglob('*.json')):
        raise RuntimeError('Refuse initial controlled selection after controlled test artifacts exist')
    payload = selection_payload(table, source_hash)
    if path.exists() and worker.read(path) != payload:
        raise RuntimeError('Controlled locked validation selection changed')
    worker.save(path, payload)
    return payload


def policies(table, selection):
    output, per_scene, selected_frames = [], [], []
    all_policy_versions = {}
    for version in VERSIONS:
        ids = sorted(table[version][250])
        oracle_tau = {sample_id: min(GRID, key=lambda tau: (table[version][tau][sample_id]['lpips'], tau)) for sample_id in ids}
        tau_maps = {'default_250': {key: 250 for key in ids},
                    'main_global': {key: selection['main_global_tau'] for key in ids},
                    'controlled_global': {key: selection['controlled_global_tau'] for key in ids},
                    'stagewise': {key: selection['tau_by_stage'][version] for key in ids},
                    'frame_GT_oracle': oracle_tau}
        aggregates = {}
        scene_tables = {}
        for label, choices in tau_maps.items():
            rows = [table[version][choices[key]][key] for key in ids]
            macro, scenes = aggregate(rows)
            aggregates[label] = macro
            scene_tables[label] = {r['scene']: r for r in scenes}
            selected_frames.extend({'version': version, 'strategy': label, 'id': key,
                                    'scene': table[version][choices[key]][key]['scene'], 'tau': choices[key],
                                    **{metric: table[version][choices[key]][key][metric] for metric in METRICS}}
                                   for key in ids)
        input_macro = {metric: aggregates['default_250']['input_' + metric] for metric in ['lpips', 'psnr', 'ssim']}
        output.append({'version': version, 'strategy': 'input_unrepaired', 'tau': None, 'frames': len(ids), **input_macro})
        for label, macro in aggregates.items():
            baseline = aggregates['default_250']['lpips']
            control = aggregates['controlled_global']['lpips']
            output.append({'version': version, 'strategy': label,
                           'tau': 'per_frame' if label == 'frame_GT_oracle' else tau_maps[label][ids[0]],
                           'frames': len(ids), **macro,
                           'lpips_gain_vs_250': baseline - macro['lpips'],
                           'relative_lpips_gain_vs_250': (baseline - macro['lpips']) / baseline,
                           'lpips_gain_vs_controlled_global': control - macro['lpips']})
            for scene, row in scene_tables[label].items():
                base = scene_tables['default_250'][scene]['lpips']
                per_scene.append({'version': version, 'strategy': label, **row,
                                  'lpips_gain_vs_250': base - row['lpips'],
                                  'relative_lpips_gain_vs_250': (base - row['lpips']) / base,
                                  'lpips_gain_vs_controlled_global': scene_tables['controlled_global'][scene]['lpips'] - row['lpips']})
        all_policy_versions[version] = aggregates
    for label in all_policy_versions['production']:
        macro = {metric: statistics.mean(all_policy_versions[v][label][metric] for v in VERSIONS) for metric in METRICS}
        baseline = statistics.mean(all_policy_versions[v]['default_250']['lpips'] for v in VERSIONS)
        global_score = statistics.mean(all_policy_versions[v]['controlled_global']['lpips'] for v in VERSIONS)
        output.append({'version': 'two_versions_equal', 'strategy': label, 'frames': 2 * len(table['production'][250]),
                       **macro, 'lpips_gain_vs_250': baseline - macro['lpips'],
                       'relative_lpips_gain_vs_250': (baseline - macro['lpips']) / baseline,
                       'lpips_gain_vs_controlled_global': global_score - macro['lpips']})
    return output, per_scene, selected_frames


def ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    output = [None] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + end - 1) / 2
        for position in order[index:end]:
            output[position] = rank
        index = end
    return output


def spearman(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    numerator = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denominator = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return numerator / denominator


def paired_preferences(samples, table, selection):
    pairs = []
    for sample in samples:
        key = sample['id']
        row = {'id': key, 'scene': sample['scene'], 'camera': sample['camera'], 'split': sample['split']}
        for version in VERSIONS:
            sorted_taus = sorted(GRID, key=lambda tau: (table[version][tau][key]['lpips'], tau))
            best, second = sorted_taus[:2]
            best_lpips = table[version][best][key]['lpips']
            row.update({f'{version}_best_tau': best, f'{version}_best_lpips': best_lpips,
                        f'{version}_second_tau': second,
                        f'{version}_best_second_margin': table[version][second][key]['lpips'] - best_lpips,
                        f'{version}_input_lpips': table[version][250][key]['input_lpips'],
                        f'{version}_input_psnr': table[version][250][key]['input_psnr'],
                        f'{version}_input_ssim': table[version][250][key]['input_ssim'],
                        f'{version}_regret_main_global': table[version][selection['main_global_tau']][key]['lpips'] - best_lpips,
                        f'{version}_regret_controlled_global': table[version][selection['controlled_global_tau']][key]['lpips'] - best_lpips,
                        f'{version}_regret_stagewise': table[version][selection['tau_by_stage'][version]][key]['lpips'] - best_lpips})
        row['input_lpips_step5000_minus_production'] = row['step5000_input_lpips'] - row['production_input_lpips']
        row['best_tau_step5000_minus_production'] = row['step5000_best_tau'] - row['production_best_tau']
        row['different_best_tau'] = row['best_tau_step5000_minus_production'] != 0
        product = row['input_lpips_step5000_minus_production'] * row['best_tau_step5000_minus_production']
        row['direction_relation'] = 'same' if product > 0 else 'opposite' if product < 0 else 'tie'
        pairs.append(row)
    scene_rows = []
    for scene in sorted({r['scene'] for r in pairs}):
        part = [r for r in pairs if r['scene'] == scene]
        entry = {'scene': scene, 'split': part[0]['split'], 'views': len(part),
                 'mean_input_lpips_delta': statistics.mean(r['input_lpips_step5000_minus_production'] for r in part),
                 'step5000_input_worse_fraction': statistics.mean(r['input_lpips_step5000_minus_production'] > 0 for r in part),
                 'mean_best_tau_delta': statistics.mean(r['best_tau_step5000_minus_production'] for r in part),
                 'different_best_tau_fraction': statistics.mean(r['different_best_tau'] for r in part),
                 'same_direction_fraction': statistics.mean(r['direction_relation'] == 'same' for r in part),
                 'opposite_direction_fraction': statistics.mean(r['direction_relation'] == 'opposite' for r in part),
                 'tie_fraction': statistics.mean(r['direction_relation'] == 'tie' for r in part),
                 'spearman_delta_quality_vs_delta_tau': spearman([r['input_lpips_step5000_minus_production'] for r in part],
                                                               [r['best_tau_step5000_minus_production'] for r in part])}
        for version in VERSIONS:
            entry[f'{version}_scene_curve_best_tau'] = min(GRID, key=lambda tau: (
                statistics.mean(table[version][tau][r['id']]['lpips'] for r in part), tau))
            for metric in ['best_second_margin', 'regret_main_global', 'regret_controlled_global', 'regret_stagewise']:
                entry[f'{version}_mean_{metric}'] = statistics.mean(r[f'{version}_{metric}'] for r in part)
        scene_rows.append(entry)
    return pairs, scene_rows


def cross_stage(table, selection, split):
    rows = []
    for version in VERSIONS:
        own_tau = selection['tau_by_stage'][version]
        own_score, _ = aggregate(list(table[version][own_tau].values()))
        for source_stage in VERSIONS:
            borrowed = selection['tau_by_stage'][source_stage]
            score, scenes = aggregate(list(table[version][borrowed].values()))
            rows.append({'split': split, 'evaluated_version': version, 'tau_selected_from_version': source_stage,
                         'borrowed_tau': borrowed, 'own_validation_tau': own_tau,
                         **score, 'lpips_loss_vs_own_stagewise': score['lpips'] - own_score['lpips']})
    return rows


def charts_and_panels(samples, val_curves, test_curves, selection, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for index, (split, curves) in enumerate([('val', val_curves), ('test', test_curves)]):
        for column, metric in enumerate(['lpips', 'psnr', 'ssim']):
            ax = axes[index, column]
            for version in VERSIONS:
                ax.plot(GRID, [curves[version][str(t)][metric] for t in GRID], marker='o', label=version)
            ax.set(title=f'{split}: matched-content {metric}', xlabel='tau', ylabel=metric)
            ax.grid(alpha=.25)
            ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'matched_tau_curves.png', dpi=180)
    fig.savefig(out / 'matched_tau_curves.pdf')
    plt.close(fig)
    panel_dir = out / 'fixed_panels'
    panel_dir.mkdir(exist_ok=True)
    chosen = [min([r for r in samples if r['scene'] == scene], key=lambda row: row['id'])
              for scene in sorted({r['scene'] for r in samples})]
    for sample in chosen:
        # Fixed source-ID rule, not selection by visual or metric outcome.
        canvas = Image.new('RGB', (5 * 384, 2 * 246), 'white')
        draw = ImageDraw.Draw(canvas)
        for row_index, version in enumerate(VERSIONS):
            sources = [('input', Path(sample['primary']['paths']['input'] if version == 'production' else sample['paths']['input'])),
                       ('GT', Path(sample['paths']['gt']))]
            for label, tau in [('tau250', 250), ('pooled', selection['controlled_global_tau']),
                               ('stagewise', selection['tau_by_stage'][version])]:
                if version == 'production':
                    path = ROOT / 'runs/single/test' / f'tau_{tau}' / 'images' / f'{sample["id"]}.png'
                else:
                    path = worker.output_dir('test', tau) / 'images' / f'{sample["id"]}.png'
                sources.append((f'{label}={tau}', path))
            for column, (label, path) in enumerate(sources):
                x, y = column * 384, row_index * 246
                with Image.open(path) as image:
                    canvas.paste(image.convert('RGB').resize((384, 216), Image.Resampling.LANCZOS), (x, y + 30))
                draw.text((x + 5, y + 5), f'{version} {label}', fill='black')
        canvas.save(panel_dir / f'{sample["scene"]}_{sample["id"]}.jpg', quality=92)
    worker.save(panel_dir / 'selection.json', {'rule': 'Smallest exposure_id in each matched test scene, fixed without scores',
                                              'ids': [r['id'] for r in chosen]})


def write_report(selection, policies_table, scene_preferences, plan, out):
    pooled = {r['strategy']: r for r in policies_table if r['version'] == 'two_versions_equal'}
    lines = ['# 同内容重建检查点对照', '',
             '本补充固定 56 个已有视角：32 个验证视角、24 个测试视角，每个视角比较 production 与 step5000 两份未编辑重建，共用同一曝光 GT。样本按来源 ID 哈希与相机覆盖预先选定，未按图像质量或候选指标筛选。production 结果通过身份和 PNG 哈希验收后复用主实验输出。', '',
             '两版本同场景、相机、位姿及 GT，并已核对模型与数据配置。但 step5000 是按源配置独立短训练，未证明它是原始训练随机轨迹的精确前缀；不同渲染入口也没有同检查点重渲染数值等价验收。因此这是同内容重建检查点比较，不能将所有差异严格归因于迭代次数。', '',
             f"主实验全局 τ={selection['main_global_tau']}；配对验证集选出的两版本共用 τ={selection['controlled_global_tau']}；分版本 τ={selection['tau_by_stage']}。这些值只由验证集确定。分版本策略使用已知渲染检查点来源，不代表从图像预测出的质量路由。", '',
             '| 测试版本 | 策略 | LPIPS↓ | PSNR↑ | SSIM↑ | LPIPS改善 vs250 | 改善 vs配对全局 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in policies_table:
        gain_default = f"{row['lpips_gain_vs_250']:.6f}" if 'lpips_gain_vs_250' in row else '—'
        gain_global = f"{row['lpips_gain_vs_controlled_global']:.6f}" if 'lpips_gain_vs_controlled_global' in row else '—'
        lines.append(f"| {row['version']} | {row['strategy']} | {row['lpips']:.6f} | {row['psnr']:.3f} | {row['ssim']:.6f} | {gain_default} | {gain_global} |")
    lines += ['', f"两版本等权后，分版本固定值相对共用固定值的 LPIPS 改善为 {pooled['stagewise']['lpips_gain_vs_controlled_global']:.6f}；逐帧 GT 事后选择的额外空间为 {pooled['frame_GT_oracle']['lpips_gain_vs_controlled_global']:.6f}。", '',
              '输入质量次序按实际 input→GT LPIPS 判定，未把训练步数直接当作质量标签。`paired_preferences.csv` 保留每个视角的输入差值、最佳 τ 变化、最佳与次佳差距及相对固定策略的 regret。`paired_preferences_per_scene.csv` 分场景展示变化方向与比例，避免仅凭最佳 τ 标签不同推断有可学习信号。', '',
              '| 场景 | step5000−production 输入LPIPS | 平均最佳τ变化 | 最佳τ不同占比 | 质量差与τ变化同向占比 |',
              '|---|---:|---:|---:|---:|']
    for row in scene_preferences:
        lines.append(f"| {row['scene']} | {row['mean_input_lpips_delta']:.6f} | {row['mean_best_tau_delta']:.1f} | {row['different_best_tau_fraction']:.1%} | {row['same_direction_fraction']:.1%} |")
    lines += ['', '测试只覆盖 3 个场景，每个场景 8 个视角，scene-0637 没有对应的现成配对输入。该小样本补充用于检查同内容差异，不能替代完整主实验或扩展为独立场景泛化结论。相关系数仅为探索性描述，不报告小样本显著性。', '',
              '完整曲线、逐场景固定策略结果及跨版本换用时间步的损失见 CSV；固定样例见 `fixed_panels/`。逐帧 oracle 需要 GT，仅约束七个候选和当前冻结权重。', '']
    (out / '同内容检查点对照报告.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--select', action='store_true')
    group.add_argument('--report', action='store_true')
    args = parser.parse_args()
    val_samples, val_table, val_hash, plan = load_split('val')
    selection_path = ROOT / 'audit/controlled_selection.json'
    if args.report and not selection_path.exists():
        raise RuntimeError('First lock controlled validation selection with --select')
    selection = lock_selection(val_table, val_hash)
    if args.select:
        print(json.dumps({'status': 'locked', 'main_global_tau': selection['main_global_tau'],
                          'controlled_global_tau': selection['controlled_global_tau'],
                          'tau_by_stage': selection['tau_by_stage']}), flush=True)
        return
    samples, table, test_hash, plan = load_split('test')
    out = ROOT / 'reports/controlled'
    out.mkdir(parents=True, exist_ok=True)
    strategies, strategy_scenes, selected_frames = policies(table, selection)
    preferences, preference_scenes = paired_preferences(samples, table, selection)
    val_preferences, val_preference_scenes = paired_preferences(val_samples, val_table, selection)
    cross = cross_stage(val_table, selection, 'val') + cross_stage(table, selection, 'test')
    curves, scene_curves, all_rows = [], [], []
    for split, split_table in [('val', val_table), ('test', table)]:
        for version in VERSIONS:
            for tau in GRID:
                macro, scenes = aggregate(list(split_table[version][tau].values()))
                curves.append({'split': split, 'version': version, 'tau': tau, **macro})
                scene_curves.extend({'split': split, 'version': version, 'tau': tau, **row} for row in scenes)
                all_rows.extend({'split': split, 'version': version, **row} for row in split_table[version][tau].values())
    for name, rows in [('per_image', all_rows), ('curves', curves), ('per_scene', scene_curves),
                       ('test_strategies', strategies), ('test_strategies_per_scene', strategy_scenes),
                       ('test_strategy_selections', selected_frames), ('paired_preferences', preferences),
                       ('paired_preferences_per_scene', preference_scenes),
                       ('val_paired_preferences', val_preferences), ('val_paired_preferences_per_scene', val_preference_scenes),
                       ('cross_stage_transfer', cross)]:
        csv_save(out / f'{name}.csv', rows)
    summary_value = {'selection': selection, 'test_strategies': strategies, 'test_preference_scenes': preference_scenes,
                     'val_views': len(val_samples), 'test_views': len(samples),
                     'val_source_rows_sha256': val_hash, 'test_source_rows_sha256': test_hash,
                     'candidate_records': len(all_rows), 'same_exact_training_prefix_verified': False,
                     'test_best_tau_counts': {v: dict(Counter(str(r[f'{v}_best_tau']) for r in preferences)) for v in VERSIONS},
                     'test_delta_quality_delta_tau_spearman': spearman([r['input_lpips_step5000_minus_production'] for r in preferences],
                                                                     [r['best_tau_step5000_minus_production'] for r in preferences]),
                     'test_scene_direction_repeats': {'input_step5000_worse_scenes': sum(r['mean_input_lpips_delta'] > 0 for r in preference_scenes),
                                                      'positive_mean_best_tau_change_scenes': sum(r['mean_best_tau_delta'] > 0 for r in preference_scenes),
                                                      'scenes': len(preference_scenes)}}
    worker.save(out / 'summary.json', summary_value)
    charts_and_panels(samples, curve_table(val_table), curve_table(table), selection, out)
    write_report(selection, strategies, preference_scenes, plan, out)
    worker.save(out / 'complete.json', {'status': 'complete', 'code_sha256': worker.sha(__file__),
                                       'summary_sha256': worker.sha(out / 'summary.json'), 'candidate_records': len(all_rows),
                                       'actual_low_stage_predictions': len(val_samples + samples) * len(GRID),
                                       'nominal_reused_predictions': len(val_samples + samples) * len(GRID)})
    print(json.dumps({'status': 'complete', 'report': str(out / '同内容检查点对照报告.md'),
                      'test_strategies': strategies}), flush=True)


if __name__ == '__main__':
    main()
