"""Prespecified postprocessing for GT-group explanatory fraction and uncertainty.

Run --freeze before examining test outcomes; run --report only after the complete
single-frame report. This file never changes model, scan, or selection rules.
"""
from __future__ import annotations

import argparse
import itertools
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from analyze import (GRID, ROOT, aggregate, digest, distribution, group_assignment,
                     load_split, manifest, quantile, read_json, save_csv, save_json, sha)

EPSILON = 1e-4
REPLICATES = 5000
SEED = 42
STABLE_MARGIN = .001
POLICIES = ('default_250', 'global_fixed', 'gt_group_fixed', 'frame_oracle')
CONTRASTS = {
    'global_gain_vs_default': ('default_250', 'global_fixed'),
    'group_gain_vs_global': ('global_fixed', 'gt_group_fixed'),
    'oracle_gain_vs_global': ('global_fixed', 'frame_oracle'),
    'oracle_gain_vs_group': ('gt_group_fixed', 'frame_oracle'),
}


def plan_fields(root):
    clusters_path = root / 'audit' / 'review_temporal_blocks.json'
    return {
        'schema_version': 1,
        'purpose': 'Postprocessing only; original scan and validation-selection rules unchanged',
        'candidate_grid': list(GRID),
        'selection_source': 'audit/selection.json; never refit global or GT-group tau using test',
        'primary_metric': 'full-frame LPIPS mean of scene means',
        'gt_quality_proxy': 'input-to-GT LPIPS; not subjective quality or verified degradation severity',
        'gt_group_thresholds': 'use existing validation-fitted tertiles unchanged',
        'r_group': '(global-group)/(global-oracle); report absolute gains; never clip ratio',
        'near_zero_absolute_lpips': EPSILON,
        'ratio_interval_rule': 'omit if any bootstrap denominator <= near-zero threshold; do not discard unstable replicates',
        'primary_uncertainty': 'exact ordered whole-scene paired percentile bootstrap, n^n resamples, equal scene weights',
        'conditional_uncertainty': 'paired temporal blocks within each fixed scene: union shared physical exposures and source windows, then overlapping intervals or gaps <= 500000 us; cameras jointly retained',
        'conditional_minimum_blocks_per_scene': 2,
        'conditional_insufficient_blocks': 'Suppress full-dataset conditional clip intervals if any scene has fewer than two blocks; retain coverage and resampling audit',
        'conditional_estimand': 'mean of scene frame means; cluster-size weighted within each bootstrap scene',
        'conditional_replicates': REPLICATES, 'random_seed': SEED,
        'confidence_level': .95, 'percentile_definition': 'linear interpolation of empirical 0.025 and 0.975 quantiles',
        'uncertainty_scope': 'four scenes limit population inference; within-scene clip intervals condition on observed scenes; no frame independence',
        'correlations': ['overall Spearman', 'within scene', 'within camera', 'within scene and camera',
                         'pooled within-scene ranks', 'pooled within-scene-and-camera ranks'],
        'correlation_ties': 'average tied ranks; undefined if either variable constant',
        'stable_winner_sensitivity': {'minimum_best_second_lpips_gap': STABLE_MARGIN, 'not_used_for_main_gains': True},
        'edited_state_sensitivity': 'Use unchanged main global tau; default/global/LPIPS oracle per edit state and scene; no per-state tau fitting',
        'no_correlation_p_values': True,
        'uncontrolled_confounders': ['degradation type unknown', 'content and GT asset appearance differences', 'other within-scene covariates'],
        'cluster_mapping_file': 'audit/review_temporal_blocks.json',
        'cluster_mapping_sha256': sha(clusters_path),
        'val_manifest_sha256': sha(root / 'audit' / 'val.jsonl'),
        'test_manifest_sha256': sha(root / 'audit' / 'test.jsonl'),
        'protocol_sha256': sha(root / 'audit' / 'protocol.json'),
    }


def freeze(root):
    fields = plan_fields(root)
    path = root / 'audit' / 'extended_analysis_plan.json'
    if path.exists():
        saved = read_json(path)
        for key, value in fields.items():
            assert saved[key] == value, f'Frozen extended-analysis decision changed: {key}'
        print('Existing extended-analysis plan verified.', flush=True)
        return saved
    assert not (root / 'reports' / 'extended' / 'summary.json').exists()
    fields.update(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                  script_sha256_at_freeze=sha(__file__),
                  disclosure='Plan and source clustering fixed without reading actual test outcomes')
    save_json(path, fields)
    print(f'Frozen extended-analysis plan: {path}', flush=True)
    return fields


def ranks(values):
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    result = [0.] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        rank = (start + 1 + end) / 2
        for j in range(start, end):
            result[indexed[j][0]] = rank
        start = end
    return result


def pearson(x, y):
    assert len(x) == len(y)
    if len(x) < 3:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    xx, yy = [v - mx for v in x], [v - my for v in y]
    denominator = math.sqrt(sum(v * v for v in xx) * sum(v * v for v in yy))
    return sum(a * b for a, b in zip(xx, yy)) / denominator if denominator > 0 else None


def spearman(rows):
    return pearson(ranks([row['input_lpips'] for row in rows]), ranks([row['oracle_tau'] for row in rows]))


def within_rank_correlation(rows, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[column] for column in columns)].append(row)
    x, y, informative = [], [], 0
    for group in groups.values():
        # Only strata with variation in both quantities identify a within-stratum
        # relationship. Rank-center and divide by n to avoid larger rank scales.
        q = ranks([row['input_lpips'] for row in group])
        t = ranks([row['oracle_tau'] for row in group])
        if len(group) < 3 or len(set(q)) < 2 or len(set(t)) < 2:
            continue
        mq, mt = statistics.fmean(q), statistics.fmean(t)
        x.extend((v - mq) / len(group) for v in q)
        y.extend((v - mt) / len(group) for v in t)
        informative += 1
    return {'rho': pearson(x, y), 'informative_strata': informative, 'total_strata': len(groups),
            'included_frames': len(x), 'excluded_constant_or_small_frames': len(rows) - len(x),
            'definition': 'Pearson of centered within-stratum fractional midranks; frame weighted; descriptive, not causal partial effect'}


def correlation_table(rows):
    results = []
    for sensitivity, selected in [('all_frames', rows),
                                  ('winner_margin_ge_0.001', [row for row in rows if row['winner_margin'] >= STABLE_MARGIN])]:
        for columns in [(), ('scene',), ('camera',), ('scene', 'camera')]:
            groups = defaultdict(list)
            for row in selected:
                groups[tuple(row[column] for column in columns)].append(row)
            for key, group in sorted(groups.items()):
                rho = spearman(group)
                results.append(dict(sensitivity=sensitivity, stratum_type='+'.join(columns) or 'overall',
                    stratum='|'.join(key) or 'all', frames=len(group), scenes=len({r['scene'] for r in group}),
                    cameras=len({r['camera'] for r in group}), rho=rho,
                    unique_oracle_taus=len({r['oracle_tau'] for r in group}),
                    input_lpips_min=min(r['input_lpips'] for r in group), input_lpips_max=max(r['input_lpips'] for r in group),
                    undefined_reason=None if rho is not None else 'too few observations or constant rank variable'))
    adjusted = {}
    for sensitivity, selected in [('all_frames', rows),
                                  ('winner_margin_ge_0.001', [row for row in rows if row['winner_margin'] >= STABLE_MARGIN])]:
        adjusted[sensitivity] = {'within_scene': within_rank_correlation(selected, ('scene',)),
                                'within_scene_camera': within_rank_correlation(selected, ('scene', 'camera'))}
    return results, adjusted


def derived(scores):
    result = {f'{name}_lpips': scores[name] for name in POLICIES}
    for label, (old, new) in CONTRASTS.items():
        absolute = scores[old] - scores[new]
        result[label] = absolute
        result[label + '_percent'] = absolute / scores[old] * 100 if scores[old] != 0 else None
    numerator, denominator = result['group_gain_vs_global'], result['oracle_gain_vs_global']
    assert denominator >= -1e-10, 'GT oracle must weakly dominate global on identical coverage'
    result['r_group'] = numerator / denominator if denominator > EPSILON else None
    result['r_group_status'] = 'defined' if denominator > EPSILON else 'undefined_near_zero_oracle_headroom'
    return result


def intervals(samples, point):
    result = {}
    for key in point:
        if key.endswith('_status'):
            continue
        values = [row[key] for row in samples]
        valid = [value for value in values if value is not None]
        undefined = len(values) - len(valid)
        # Do not produce a conditional-on-denominator-being-large ratio interval.
        allowed = bool(valid) and not undefined and point[key] is not None
        result[key] = {'point': point[key], 'lower_95': quantile(valid, .025) if allowed else None,
                       'upper_95': quantile(valid, .975) if allowed else None,
                       'replicates': len(values), 'undefined_replicates': undefined,
                       'status': 'descriptive_percentile_interval' if allowed else 'undefined_or_unstable_denominator'}
    return result


def exact_scene_bootstrap(scene_scores):
    scenes = sorted(scene_scores)
    assert len(scenes) <= 6, 'Exact ordered bootstrap grows as n^n'
    samples = []
    for indices in itertools.product(range(len(scenes)), repeat=len(scenes)):
        scores = {policy: statistics.fmean(scene_scores[scenes[index]][policy] for index in indices)
                  for policy in POLICIES}
        samples.append(derived(scores))
    return samples


def validate_clusters(root, metadata, clusters):
    assignments = clusters['assignments']['test']
    assert set(assignments) == set(metadata), 'Clip clustering must cover full test manifest exactly'
    cluster_scenes = defaultdict(set)
    for key, record in assignments.items():
        assert record['scene'] == metadata[key]['scene']
        cluster_scenes[record['cluster_id']].add(record['scene'])
    assert all(len(value) == 1 for value in cluster_scenes.values()), 'Cluster crosses scenes'
    # Shared source windows may never become independent camera/clip units.
    window_cluster = defaultdict(set)
    for record in assignments.values():
        for source in record.get('source_window_ids', []):
            window_cluster[(record['scene'], source)].add(record['cluster_id'])
    assert all(len(value) == 1 for value in window_cluster.values()), 'Shared source window split across bootstrap clusters'
    return assignments


def conditional_clip_bootstrap(rows, assignments):
    import numpy as np
    by_scene = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_scene[row['scene']][assignments[row['id']]['cluster_id']].append(row)
    blocks, coverage = {}, {}
    for scene, clusters in sorted(by_scene.items()):
        ordered = sorted(clusters)
        sizes = np.array([len(clusters[key]) for key in ordered], dtype=np.float64)
        sums = np.array([[sum(row[policy + '_lpips'] for row in clusters[key]) for policy in POLICIES]
                         for key in ordered], dtype=np.float64)
        blocks[scene] = (sizes, sums)
        coverage[scene] = {'clusters': len(ordered), 'frames': int(sizes.sum()),
                           'min_cluster_frames': int(sizes.min()), 'max_cluster_frames': int(sizes.max()),
                           'cluster_ids': ordered, 'cluster_size_distribution': distribution(list(map(int, sizes)))}
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(REPLICATES):
        scene_values = []
        for scene in sorted(blocks):
            sizes, sums = blocks[scene]
            indices = rng.integers(len(sizes), size=len(sizes))
            scene_values.append(sums[indices].sum(axis=0) / sizes[indices].sum())
        combined = np.mean(scene_values, axis=0)
        samples.append(derived({policy: float(combined[i]) for i, policy in enumerate(POLICIES)}))
    return samples, coverage


def build_rows(metadata, table, selection):
    rows = []
    global_tau = selection['global_tau']
    group_fit = selection['gt_quality_diagnostic']
    for key in sorted(metadata):
        values = sorted((table[tau][key]['lpips'], tau) for tau in GRID)
        oracle_tau = values[0][1]
        base = table[250][key]
        label = group_assignment(base['input_lpips'], group_fit['cuts'])
        assert label in group_fit['tau_by_group'], f'Validation has no choice for GT group {label}'
        group_tau = group_fit['tau_by_group'][label]
        policy_taus = {'default_250': 250, 'global_fixed': global_tau,
                       'gt_group_fixed': group_tau, 'frame_oracle': oracle_tau}
        scores = {policy: table[tau][key]['lpips'] for policy, tau in policy_taus.items()}
        rows.append(dict(id=key, scene=base['scene'], camera=base['camera'], edited=metadata[key]['edited'], input_lpips=base['input_lpips'],
                         gt_group=label, global_tau=global_tau, gt_group_tau=group_tau, oracle_tau=oracle_tau,
                         winner_margin=values[1][0] - values[0][0], delta=scores['global_fixed'] - scores['frame_oracle'],
                         candidate_range=values[-1][0] - values[0][0],
                         **{policy + '_lpips': score for policy, score in scores.items()},
                         **{policy + '_' + metric: table[tau][key][metric] for policy, tau in policy_taus.items()
                            for metric in ('psnr', 'ssim')}))
    return rows


def edit_state_diagnostic(rows):
    summaries, scene_rows = [], []
    for edited in (False, True):
        selected = [row for row in rows if row['edited'] is edited]
        if not selected:
            summaries.append({'edited': edited, 'frames': 0, 'scenes': 0, 'status': 'no_coverage'})
            continue
        _, state_scenes, point = scene_summaries(selected)
        for item in state_scenes:
            part = [row for row in selected if row['scene'] == item['scene']]
            item.update(edited=edited)
            for policy in ('default_250', 'global_fixed', 'frame_oracle'):
                for metric in ('psnr', 'ssim'):
                    item[policy + '_' + metric] = statistics.fmean(row[policy + '_' + metric] for row in part)
            scene_rows.append(item)
        summary = dict(edited=edited, frames=len(selected), scenes=len(state_scenes), status='covered', **point)
        for policy in ('default_250', 'global_fixed', 'frame_oracle'):
            for metric in ('psnr', 'ssim'):
                summary[policy + '_' + metric] = statistics.fmean(row[policy + '_' + metric] for row in state_scenes)
        summaries.append(summary)
    return {'scene_equal': summaries, 'per_scene': scene_rows,
            'global_tau': 'Unchanged main validation-selected tau; no edit-state-specific refitting',
            'interpretation': 'Edit state is not reconstruction quality. Unedited coverage is a sensitivity check for restoration; edited full-reference scores may include generated-asset versus real-GT identity/appearance differences.'}


def scene_summaries(rows):
    scenes = sorted({row['scene'] for row in rows})
    scores, output = {}, []
    for scene in scenes:
        part = [row for row in rows if row['scene'] == scene]
        scores[scene] = {policy: statistics.fmean(row[policy + '_lpips'] for row in part) for policy in POLICIES}
        output.append(dict(scene=scene, frames=len(part), **derived(scores[scene])))
    point = derived({policy: statistics.fmean(scores[scene][policy] for scene in scenes) for policy in POLICIES})
    return scores, output, point


def plot(root, rows, scene_rows, correlations, ci):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = root / 'reports' / 'extended'
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for key, ax, label in [('delta', axes[0, 0], 'Global LPIPS minus GT oracle LPIPS'),
                            ('winner_margin', axes[0, 1], 'Second-best minus best LPIPS')]:
        values = sorted(row[key] for row in rows)
        ax.step([values[0]] + values, [0.] + [(i + 1) / len(values) for i in range(len(values))], where='post')
        ax.set(xlabel=label, ylabel='Fraction of frames', title='Descriptive empirical distribution')
        ax.grid(alpha=.25)
    # Values occupy only seven y positions; alpha exposes multiplicity without
    # introducing random jitter that could imply continuous tau measurements.
    for scene in sorted({row['scene'] for row in rows}):
        part = [row for row in rows if row['scene'] == scene]
        axes[1, 0].scatter([r['input_lpips'] for r in part], [r['oracle_tau'] for r in part], s=9, alpha=.25, label=scene)
    axes[1, 0].set(xlabel='Input-to-GT LPIPS (not subjective quality)', ylabel='LPIPS oracle tau', yticks=GRID)
    axes[1, 0].legend(fontsize=7)
    labels = ['global_gain_vs_default', 'group_gain_vs_global', 'oracle_gain_vs_global']
    for i, name in enumerate(labels):
        entry = ci[name]
        point, lo, hi = entry['point'], entry['lower_95'], entry['upper_95']
        axes[1, 1].plot([lo, hi], [i, i], color='black')
        axes[1, 1].scatter([point], [i], color='black', zorder=3)
        for row in scene_rows:
            axes[1, 1].scatter([row[name]], [i], marker='x', alpha=.6)
    axes[1, 1].axvline(0, color='grey', linestyle=':')
    axes[1, 1].set(yticks=list(range(3)), yticklabels=['Global vs 250', 'GT group vs global', 'GT oracle vs global'],
                   xlabel='Absolute LPIPS improvement', title='Four-scene exact bootstrap; crosses: each scene')
    fig.tight_layout()
    for suffix in ('pdf', 'png'):
        fig.savefig(out / f'extended_diagnostics.{suffix}', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    selected = [row for row in correlations if row['sensitivity'] == 'all_frames' and row['stratum_type'] == 'scene+camera']
    labels, values = [], []
    for row in selected:
        if row['rho'] is not None:
            labels.append(row['stratum'].replace('CAM_', ''))
            values.append(row['rho'])
    if values:
        ax.bar(range(len(values)), values)
        ax.set(xticks=range(len(values)), xticklabels=labels, ylabel='Descriptive Spearman rho', ylim=(-1, 1))
        ax.tick_params(axis='x', labelrotation=75, labelsize=7)
    else:
        ax.text(.5, .5, 'No informative scene-camera strata', transform=ax.transAxes, ha='center')
    ax.axhline(0, color='grey', linewidth=1)
    ax.set_title('Quality proxy vs oracle tau within scene and camera; no independence-based p-values')
    fig.tight_layout()
    for suffix in ('pdf', 'png'):
        fig.savefig(out / f'within_stratum_correlations.{suffix}', dpi=180)
    plt.close(fig)


def format_number(value, digits=6):
    return '未定义' if value is None else f'{value:.{digits}f}'


def write_note(root, summary, scene_rows, correlations):
    point = summary['point_estimates']
    primary = summary['scene_bootstrap']['intervals']
    conditional = summary['conditional_clip_bootstrap']
    overall = next(row for row in correlations if row['sensitivity'] == 'all_frames' and row['stratum_type'] == 'overall')
    adjusted = summary['rank_correlations_adjusted']['all_frames']['within_scene_camera']
    lines = ['# 时间步扫描补充分析：质量解释能力与统计不确定性', '',
        f'最佳全局固定→逐帧 GT oracle 的场景等权 LPIPS 余量为 {point["oracle_gain_vs_global"]:.6f}；'
        f'GT 质量分组相对全局固定取得 {point["group_gain_vs_global"]:.6f} 的改善。'
        f'R_group={format_number(point["r_group"], 4)}。', '',
        'R_group=(L_global−L_group)/(L_global−L_oracle)，使用相同完整测试覆盖和相同场景等权规则。'
        f'当分母≤{EPSILON:g} LPIPS 时不报告比例；这是预先固定的数值稳定性阈值，不是收益是否有意义的科研门槛。'
        '负比例会原样保留，表示验证集选定的分组规则在测试集退化。该比例只表示三个 GT 质量组取得了多少候选选择余量，'
        '不是模型解释方差，也不是无需 GT 的预测能力。', '',
        '| 对比 | LPIPS 绝对改善 | 相对改善 | 四场景精确 Bootstrap 95% 区间 |',
        '|---|---:|---:|---|']
    names = {'global_gain_vs_default': '全局固定相对默认 250', 'group_gain_vs_global': 'GT 分组相对全局固定',
             'oracle_gain_vs_global': 'GT oracle 相对全局固定', 'oracle_gain_vs_group': 'GT oracle 相对 GT 分组'}
    for key, label in names.items():
        entry = primary[key]
        lines.append(f'| {label} | {point[key]:.6f} | {format_number(point[key + "_percent"], 2)}% | '
                     f'[{format_number(entry["lower_95"])}, {format_number(entry["upper_95"])}] |')
    r_ci = primary['r_group']
    lines += ['', f'R_group 的场景重采样区间：[{format_number(r_ci["lower_95"], 4)}, {format_number(r_ci["upper_95"], 4)}]；'
              f'不稳定重采样数 {r_ci["undefined_replicates"]}/{r_ci["replicates"]}。只要重采样支持中出现近零分母，就不对剩余样本强行计算比例区间。', '',
              '## 重采样单位与解释范围', '',
              f'主区间枚举 {summary["scene_bootstrap"]["replicates"]} 个有序场景有放回样本。每次同时重采样所有策略的同一场景，'
              '每个抽到的场景等权，完整保留其所有相邻帧和相机。四个场景无法充分刻画新场景分布；这些是小样本描述性区间，'
              '不能把区间未跨零当作足以支持广泛泛化的显著性证明。', '',
              '补充重采样在四个既定场景内使用保守时间块：共享实拍曝光和来源窗口先合并，时间区间相交或间隔不超过 0.5 秒的分量再次合并；六相机不拆开。每次把整个时间块及全部帧一起抽取，'
              '按所抽帧数求各场景均值再场景等权。因此它估计的是固定场景内片段构成变化，不能代替跨场景不确定性。'
              '分量之间仍可能有未建模的时间或内容相关，条件区间也应谨慎解释。', '',
              f'条件片段重采样 {conditional["replicates"]} 次；状态为 {conditional["status"]}。'
              '任一场景少于两个时间块时，不报告完整测试集的条件片段区间，避免把无法估计的场景内变化记作零不确定性。'
              '覆盖和可报告区间见 [conditional_clip_intervals.csv](conditional_clip_intervals.csv)。', '',
              '| 场景 | 帧数 | 全局相对 250 | GT 分组相对全局 | GT oracle 相对全局 | R_group |',
              '|---|---:|---:|---:|---:|---:|']
    for row in scene_rows:
        lines.append(f'| {row["scene"]} | {row["frames"]} | {row["global_gain_vs_default"]:.6f} | '
                     f'{row["group_gain_vs_global"]:.6f} | {row["oracle_gain_vs_global"]:.6f} | {format_number(row["r_group"], 4)} |')
    delta = summary['frame_distributions']['delta']
    margin = summary['frame_distributions']['winner_margin']
    lines += ['', '## 逐帧收益与时间步标签稳定性', '',
              f'逐帧 Δ 的中位数为 {delta["p50"]:.6f}，90 分位数为 {delta["p90"]:.6f}；最佳与次佳 LPIPS 差 m 的中位数为 {margin["p50"]:.6f}。'
              '完整经验分布见图和 CSV；这些是帧分布描述，不把帧数当作独立证据量。', '',
              '## 质量与时间步偏好的关联', '',
              f'input→GT LPIPS 与 oracle τ 的总体 Spearman ρ={format_number(overall["rho"], 4)}。'
              f'在 scene×camera 内分别求秩、去中心并汇总的相关为 {format_number(adjusted["rho"], 4)}，'
              f'纳入 {adjusted["included_frames"]} 帧、{adjusted["informative_strata"]} 个有信息的分层。'
              '该汇总量是分层内秩的描述性相关，不是具有因果含义的“控制后效应”。', '',
              '原始总体相关可能被场景或相机混杂。逐场景、逐相机和 scene×camera 的结果均单列；相机内统计仍可能混有场景因素。'
              '另以预先固定的 m≥0.001 子集做标签稳定性敏感性分析，该筛选依赖 GT，不参与主要收益计算。'
              '输入 LPIPS 越大表示离实拍 GT 越远，其中可能包含内容/身份差异，不保证主观质量更差。现有退化类型没有可靠标签，'
              '因此这份分析不能控制退化类型，也不能从相关性推出质量导致时间步偏好改变。', '',
              '## 编辑状态敏感性检查', '',
              '以下两组都沿用主实验验证集选定的同一全局 τ，不另选组内常数。edited 不是重建质量标签。'
              '生成资产与实拍 GT 的身份/外观可能存在差异，因此 edited 的全参考指标仅表示当前数据目标下的距离，不能叫作资产保真度。'
              'unedited 子集用于观察时间步收益是否也出现在无资产编辑的重建修复中；它仍是观察性子集，不能自动消除场景差异。', '',
              '| 编辑状态 | 帧数 | 场景数 | 默认 LPIPS | 全局 LPIPS | Oracle LPIPS | 全局相对默认 | Oracle 相对全局 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary['edit_state_diagnostic']['scene_equal']:
        if row['frames']:
            lines.append(f'| {row["edited"]} | {row["frames"]} | {row["scenes"]} | {row["default_250_lpips"]:.6f} | '
                         f'{row["global_fixed_lpips"]:.6f} | {row["frame_oracle_lpips"]:.6f} | '
                         f'{row["global_gain_vs_default"]:.6f} | {row["oracle_gain_vs_global"]:.6f} |')
        else:
            lines.append(f'| {row["edited"]} | 0 | 0 | 无覆盖 | — | — | — | — |')
    lines += ['', '逐场景结果与同一选择对应的 PSNR/SSIM 见 [edit_state_per_scene.csv](edit_state_per_scene.csv)。', '',
              '## 文件与冻结规则', '',
              '- [完整摘要及协议身份](summary.json)',
              '- [逐帧 Δ、m、策略及分组](per_frame.csv)',
              '- [全部分层相关系数](spearman_by_stratum.csv)',
              '- [四场景区间](scene_bootstrap_intervals.csv)',
              '- [图表 PDF](extended_diagnostics.pdf)',
              '- [scene×camera 相关图 PDF](within_stratum_correlations.pdf)', '',
              '候选、选择目标、GT 分组阈值和各组时间步全部沿用原验证集锁定结果。补充分析规则和来源窗口映射在读取实际测试成绩前固定，'
              '未改变主扫描、模型、指标或清单，也没有训练预测器。', '']
    (root / 'reports' / 'extended' / '补充分析.md').write_text('\n'.join(lines))


def report(root):
    path = root / 'audit' / 'extended_analysis_plan.json'
    plan = read_json(path)
    for key, value in plan_fields(root).items():
        assert plan[key] == value, f'Extended-analysis plan identity changed: {key}'
    selection = read_json(root / 'audit' / 'selection.json')
    main_identity = read_json(root / 'reports' / 'report_identity.json')
    assert main_identity['selection_sha256'] == sha(root / 'audit' / 'selection.json')
    val_meta, val_table, val_hash, _ = load_split(root, 'val', verify_images=False)
    assert val_hash == selection['val_rows_sha256'], 'Validation lock mismatch'
    metadata, table, test_hash, _ = load_split(root, 'test', verify_images=False)
    clusters = read_json(root / 'audit' / 'review_temporal_blocks.json')
    assignments = validate_clusters(root, metadata, clusters)
    rows = build_rows(metadata, table, selection)
    scene_scores, scene_rows, point = scene_summaries(rows)
    assert len(scene_scores) == 4, 'Primary study prespecified four test scenes'
    primary_samples = exact_scene_bootstrap(scene_scores)
    primary_intervals = intervals(primary_samples, point)
    conditional_samples, coverage = conditional_clip_bootstrap(rows, assignments)
    conditional_intervals = intervals(conditional_samples, point)
    unreplicated_scenes = [scene for scene, value in coverage.items() if value['clusters'] < 2]
    if unreplicated_scenes:
        for entry in conditional_intervals.values():
            entry.update(lower_95=None, upper_95=None, status='insufficient_within_scene_blocks',
                         unreplicated_scenes=unreplicated_scenes)
    correlations, adjusted = correlation_table(rows)
    edited_diagnostic = edit_state_diagnostic(rows)
    out = root / 'reports' / 'extended'
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / 'per_frame.csv', rows)
    save_csv(out / 'per_scene.csv', scene_rows)
    save_csv(out / 'spearman_by_stratum.csv', correlations)
    save_csv(out / 'edit_state_scene_equal.csv', edited_diagnostic['scene_equal'])
    save_csv(out / 'edit_state_per_scene.csv', edited_diagnostic['per_scene'])
    save_csv(out / 'scene_bootstrap_intervals.csv', [dict(quantity=k, **v) for k, v in primary_intervals.items()])
    save_csv(out / 'conditional_clip_intervals.csv', [dict(quantity=k, **v) for k, v in conditional_intervals.items()])
    save_csv(out / 'scene_bootstrap_replicates.csv', primary_samples)
    save_csv(out / 'conditional_clip_replicates.csv', conditional_samples)
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        source='Complete single_history0 results; main report identities validated',
        frames=len(rows), scenes=len(scene_scores), test_rows_sha256=test_hash,
        selection_sha256=sha(root / 'audit' / 'selection.json'),
        plan_sha256=sha(path), script_sha256=sha(__file__), plan=plan,
        point_estimates=point, per_scene=scene_rows,
        frame_distributions={name: distribution([row[name] for row in rows]) for name in ('delta', 'winner_margin', 'candidate_range')},
        rank_correlations_adjusted=adjusted,
        rank_correlations_by_stratum=correlations,
        edit_state_diagnostic=edited_diagnostic,
        scene_bootstrap={'replicates': len(primary_samples), 'intervals': primary_intervals,
                         'scope': 'Four complete scenes; exact resampling distribution, not exact population confidence coverage'},
        conditional_clip_bootstrap={'replicates': len(conditional_samples), 'intervals': conditional_intervals,
                                    'status': 'insufficient_within_scene_blocks' if unreplicated_scenes else 'descriptive_conditional_intervals',
                                    'unreplicated_scenes': unreplicated_scenes,
                                    'cluster_coverage': coverage,
                                    'scope': 'Conditional on four observed scenes; conservative temporal blocks jointly retain cameras; no full-dataset interval when any scene lacks within-scene replication'},
        caveat='GT-dependent groups and oracle; descriptive correlations; no causal quality claim or achieved adaptive-model gain')
    save_json(out / 'summary.json', summary)
    plot(root, rows, scene_rows, correlations, primary_intervals)
    write_note(root, summary, scene_rows, correlations)
    print(f'Extended analysis completed: {out / "补充分析.md"}', flush=True)


def self_test():
    assert ranks([1, 1, 4, 2]) == [1.5, 1.5, 4., 3.]
    assert abs(pearson([1, 2, 3], [2, 4, 6]) - 1) < 1e-12
    assert pearson([1, 1, 1], [2, 3, 4]) is None
    sample = derived(dict(default_250=.4, global_fixed=.3, gt_group_fixed=.32, frame_oracle=.28))
    assert abs(sample['r_group'] + 1) < 1e-10
    tiny = derived(dict(default_250=.4, global_fixed=.3, gt_group_fixed=.3, frame_oracle=.299999))
    assert tiny['r_group'] is None
    scenes = {str(i): dict(default_250=.4, global_fixed=.3, gt_group_fixed=.29, frame_oracle=.28) for i in range(4)}
    boot = exact_scene_bootstrap(scenes)
    assert len(boot) == 256
    assert abs(intervals(boot, boot[0])['group_gain_vs_global']['lower_95'] - .01) < 1e-10
    bad = boot.copy(); bad[0] = tiny
    assert intervals(bad, boot[0])['r_group']['lower_95'] is None
    rows = [dict(input_lpips=i, oracle_tau=50 + i * 50, scene='s', camera='c', winner_margin=.01) for i in range(5)]
    assert abs(within_rank_correlation(rows, ('scene', 'camera'))['rho'] - 1) < 1e-10
    print('Extended-analysis self-test passed: ties, constant ranks, ratio guards, paired scene bootstrap, within-stratum ranks.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', action='store_true')
    action.add_argument('--report', action='store_true')
    action.add_argument('--self-test', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.root)
    elif args.report:
        report(args.root)
    else:
        self_test()
