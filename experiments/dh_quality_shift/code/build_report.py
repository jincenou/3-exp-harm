#!/usr/bin/env python3
"""Build the Chinese result report and PNG/PDF figures from complete analyses.

No model invocation and no fabricated fallback data. Run --check-only before
publication; missing or inconsistent sources abort before creating the report.
Matplotlib is imported only after source validation. Every consumed artifact is
hashed in reports/artifact_manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
GRID = [50, 100, 175, 250, 350, 500, 750]
METRICS = ['lpips', 'psnr', 'ssim']
QUALITY = ['production', '5k']
COLORS = {'production': '#2471A3', '5k': '#D47B24'}
SPLIT = {'all': '全 34 场景描述', 'val': '开发集', 'test': '旧测试场景确认', 'train': '训练场景描述'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def num(value, places=6):
    if value is None:
        return '缺失'
    if not math.isfinite(float(value)):
        raise ValueError(f'Nonfinite report value: {value}')
    return f'{float(value):.{places}f}'


def pct(value):
    return '缺失' if value is None else f'{100 * value:.3f}%'


def text_value(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(text_value(h) for h in headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(text_value(v) for v in row) + ' |' for row in rows]])


class Sources:
    def __init__(self, root):
        self.root = root
        self.used = {}

    def path(self, value):
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def track(self, value):
        p = self.path(value)
        if not p.is_file():
            raise FileNotFoundError(f'Required result missing: {p}')
        self.used[str(p)] = {'sha256': sha(p), 'bytes': p.stat().st_size}
        return p

    def json(self, value):
        return json.loads(self.track(value).read_text())

    def csv(self, value):
        output = []
        with self.track(value).open(newline='') as stream:
            for row in csv.DictReader(stream):
                for key, val in row.items():
                    if val == '':
                        row[key] = None
                    elif key == 'tau' and val != 'input':
                        row[key] = int(val)
                    elif key in METRICS or key.startswith(('background_', 'asset_', 'n_')) or key.endswith(('_minus_production', '_minus_5k')):
                        row[key] = float(val)
                output.append(row)
        return output


def curve(report, version):
    return {int(t): float(v) for t, v in report['curves'][version].items()}


def global_metric(rows, version, metric, tau):
    matches = [r[metric] for r in rows if r['version'] == version and r['tau'] == tau]
    if len(matches) != 1:
        raise ValueError(f'Expected one {version}/{metric}/{tau}, got {len(matches)}')
    return matches[0]


def validate_pair_report(sources, report, plan_sha, label):
    if report['preregistered_plan_sha256'] != plan_sha:
        raise ValueError(f'{label}: changed statistical plan')
    p = sources.track(report['manifest_path'])
    if sha(p) != report['manifest_sha256']:
        raise ValueError(f'{label}: changed manifest')
    if set(report['curves']) != set(QUALITY):
        raise ValueError(f'{label}: incorrect version support')
    for version in QUALITY:
        values = curve(report, version)
        if sorted(values) != report['grid'] or not set(GRID).issubset(values):
            raise ValueError(f'{label}: incorrect candidate support')
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f'{label}: nonfinite curve')
    locked = report.get('locked_selection')
    if locked and locked['selection_split'] != 'val':
        raise ValueError(f'{label}: policies not selected on development data')
    if 'fixed_strategy_effects' in report:
        a, b, c = (locked[k] for k in ['a', 'b', 'c'])
        p, k = (curve(report, q) for q in QUALITY)
        expected = {'E_prod': p[b]-p[a], 'E_5k': k[a]-k[b],
                    'gain_vs_joint': (p[c]+k[c]-p[a]-k[b])/2,
                    'gain_vs_250': (p[250]+k[250]-p[a]-k[b])/2}
        for key, value in expected.items():
            if not math.isclose(report['fixed_strategy_effects'][key], value, abs_tol=1e-12):
                raise ValueError(f'{label}: inconsistent policy arithmetic {key}')


def load_all(root):
    s = Sources(root)
    plan = s.json('audit/statistical_plan.json')
    plan_sha = sha(root / 'audit/statistical_plan.json')
    result = {'plan': plan, 'pair_audit': s.json('audit/pair_audit.json'),
              'external': s.json('audit/external_summary.json'),
              'renderer': s.json('audit/renderer_version_review.json'), 'experiments': {}}
    for ex in ['A', 'B']:
        block = {}
        for name, stem in [('develop', 'val_coarse_develop'), ('locked', 'val_fine_lock'),
                           ('test_coarse', 'test_coarse_report'), ('test', 'test_fine_report'),
                           ('all', 'all_coarse_report')]:
            report = s.json(f'reports/{ex}/{stem}.json')
            validate_pair_report(s, report, plan_sha, f'{ex}/{stem}')
            block[name] = report
        for split, grid in [('all', 'coarse'), ('val', 'coarse'), ('val', 'fine'),
                            ('test', 'coarse'), ('test', 'fine')]:
            label = f'{split}_{grid}'
            block[label + '_global'] = s.csv(f'reports/{ex}/{label}_global_curves.csv')
            block[label + '_scene'] = s.csv(f'reports/{ex}/{label}_scene_curves.csv')
            block[label + '_input'] = s.csv(f'reports/{ex}/{label}_input_global_metrics.csv')
            block[label + '_input_scene'] = s.csv(f'reports/{ex}/{label}_input_scene_metrics.csv')
        block['input_paired_scenes'] = s.csv(f'reports/{ex}/all_coarse_input_paired_scenes.csv')
        for name, label in [('develop', 'val_coarse'), ('locked', 'val_fine'),
                            ('test_coarse', 'test_coarse'), ('test', 'test_fine'), ('all', 'all_coarse')]:
            for q in QUALITY:
                for t, value in curve(block[name], q).items():
                    measured = global_metric(block[label + '_global'], q, 'lpips', t)
                    if not math.isclose(measured, value, abs_tol=1e-12):
                        raise ValueError(f'{ex}/{label}: CSV and JSON disagree')
        result['experiments'][ex] = block
    result['same_support'] = s.json('reports/A/test_fine_B_support_report.json')
    validate_pair_report(s, result['same_support'], plan_sha, 'A/test_same_B_support')
    result['semantic_clean'] = s.json('reports/B/test_fine_semantic_clean_report.json')
    validate_pair_report(s, result['semantic_clean'], plan_sha, 'B/test_semantic_clean')
    result['semantic_clean_val'] = s.json('reports/B/val_coarse_semantic_clean_report.json')
    validate_pair_report(s, result['semantic_clean_val'], plan_sha, 'B/val_semantic_clean')
    support_path = s.track(result['same_support']['cohort_manifest_path'])
    if sha(support_path) != result['same_support']['cohort_manifest_sha256']:
        raise ValueError('Changed A/B common exposure cohort')
    result['next50'] = s.json('reports/next50/all_coarse_next50.json')
    if result['next50']['preregistered_plan_sha256'] != plan_sha:
        raise ValueError('Next50 statistical plan differs')
    next_manifest = s.track(result['next50']['manifest_path'])
    if sha(next_manifest) != result['next50']['manifest_sha256']:
        raise ValueError('Next50 manifest differs')
    result['next50_scene'] = s.csv('reports/next50/all_coarse_scene_curves.csv')
    next_diag = result['next50']['diagnostic']
    for row in next_diag['scenes']:
        c = {int(r['tau']): r['lpips'] for r in result['next50_scene'] if r['scene'] == row['scene']}
        if set(c) != set(GRID) or not math.isclose(c[250]-min(c.values()), row['D_s'], abs_tol=1e-12):
            raise ValueError(f'Incorrect Next50 D_s: {row["scene"]}')
    for kind in ['longseq', 'zero_edit_supplement']:
        summary = s.json(f'reports/{kind}/summary.json')
        if summary.get('status') not in ('complete', 'passed'):
            raise ValueError(f'{kind} is not complete: {summary.get("status")}')
        result[kind] = summary
        for info in summary.get('artifacts', {}).values():
            if isinstance(info, dict) and 'path' in info and 'sha256' in info:
                p = s.track(info['path'])
                if sha(p) != info['sha256']:
                    raise ValueError(f'{kind}: artifact SHA mismatch {p}')
    result['longseq_curves'] = s.csv('reports/longseq/curves.csv')
    if result['longseq'].get('selected_on_longseq') is not False:
        raise ValueError('Long-sequence policies must be locked on external development data')
    visual_receipt = root / 'reports/visual_cases/receipt.json'
    if visual_receipt.is_file():
        visual = s.json(visual_receipt)
        if visual.get('status') != 'passed' or not visual.get('cases') or visual.get('exact_recorded_rgb_match') is not True:
            raise ValueError('Visual receipt exists but has not passed verification')
        s.track('reports/visual_cases.md')
        for case in visual['cases']:
            panel = s.track(case['panel'])
            if sha(panel) != case['panel_sha256']:
                raise ValueError(f'Changed visual panel: {panel}')
            if case.get('asset_panel'):
                panel = s.track(case['asset_panel'])
                if sha(panel) != case['asset_panel_sha256']:
                    raise ValueError(f'Changed visual asset crop: {panel}')
            for image in case.get('images', []):
                path = s.track(image['image_path'])
                if sha(path) != image['image_sha256']:
                    raise ValueError(f'Changed visual candidate image: {path}')
        result['visuals'] = visual
    s.track('code/build_report.py')
    return s, result


def make_plots(root, data):
    cache = root / 'cache/report_matplotlib'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .2,
                         'savefig.dpi': 220, 'pdf.fonttype': 42})
    out = root / 'reports/figures'
    out.mkdir(parents=True, exist_ok=True)
    outputs = []

    def finish(fig, stem):
        fig.tight_layout()
        for extension in ['png', 'pdf']:
            path = out / f'{stem}.{extension}'
            fig.savefig(path, bbox_inches='tight')
            outputs.append(path)
        plt.close(fig)

    for ex, b in data['experiments'].items():
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
        for i, (label, title) in enumerate([('val', 'Development'), ('test', 'Historical test')]):
            rows = b[label + '_fine_global']
            for j, metric in enumerate(METRICS):
                ax = axes[i, j]
                for q in QUALITY:
                    values = sorted((r['tau'], r[metric]) for r in rows if r['version'] == q)
                    ax.plot([t for t, _ in values], [v for _, v in values], 'o-', ms=4, color=COLORS[q], label=q)
                ax.axvline(250, color='#777777', ls='--', lw=1, label='Official 250' if i == j == 0 else None)
                ax.set(xlabel='Timestep', ylabel=metric.upper() + (' (dB)' if metric == 'psnr' else ''),
                       title=f'{ex}: {title} - {metric.upper()}')
        axes[0, 0].legend(frameon=False)
        finish(fig, f'{ex}_development_test_curves')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, ex in zip(axes, ['A', 'B']):
        for q in QUALITY:
            c = curve(data['experiments'][ex]['all'], q)
            ax.plot(GRID, [c[t] for t in GRID], 'o-', color=COLORS[q], label=q)
        ax.set(title=f'{ex}: all-scene descriptive curve', xlabel='Timestep', ylabel='LPIPS')
        ax.axvline(250, color='#777777', ls='--', lw=1)
        ax.legend(frameon=False)
    finish(fig, 'all_scene_coarse_curves')
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, report, style in [('A: unedited, B exposure support', data['same_support'], '--'),
                                 ('B: visible insertion', data['experiments']['B']['test'], '-')]:
        for q in QUALITY:
            c = curve(report, q)
            ax.plot(GRID, [c[t] for t in GRID], marker='o', linestyle=style, color=COLORS[q], label=f'{name}; {q}')
    ax.set(xlabel='Timestep', ylabel='LPIPS', title='Historical test: identical physical exposure support')
    ax.legend(frameon=False, fontsize=8)
    finish(fig, 'A_B_same_exposures')
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax, ex in zip(axes, ['A', 'B']):
        values = sorted(data['experiments'][ex]['input_paired_scenes'], key=lambda x: x['scene'])
        differences = [r['psnr_production_minus_5k'] for r in values]
        ax.bar(range(len(values)), differences, color=['#2471A3' if x >= 0 else '#D47B24' for x in differences])
        ax.axhline(0, color='#555555', lw=1)
        ax.set(title=f'{ex}: raw input quality by scene', ylabel='PSNR(production) - PSNR(5k), dB')
    axes[-1].set_xticks(range(len(values)), [r['scene'].removeprefix('scene-') for r in values], rotation=70)
    axes[-1].set_xlabel('Scene (all splits; descriptive)')
    finish(fig, 'raw_input_quality_by_scene')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, ex in zip(axes, ['A', 'B']):
        report = data['experiments'][ex]['test']
        effects = report['fixed_strategy_effects']
        intervals = report['fixed_strategy_resampling'].get('percentile_95_intervals', {})
        keys = ['E_prod', 'E_5k', 'gain_vs_joint', 'gain_vs_250']
        for i, key in enumerate(keys):
            value = effects[key]
            ax.plot(i, value, 'o', color='#2471A3')
            if key in intervals:
                lo, hi = intervals[key]
                ax.vlines(i, lo, hi, color='#2471A3')
                ax.hlines([lo, hi], i-.06, i+.06, color='#2471A3')
        ax.axhline(0, color='#555555', lw=1)
        ax.set_xticks(range(4), ['Prod exchange', '5k exchange', 'Gain vs joint', 'Gain vs 250'], rotation=20)
        ax.set(title=f'{ex}: locked policy effects', ylabel='LPIPS reduction (positive is better)')
        chosen=report['locked_selection']
        if chosen['a']==chosen['b']==chosen['c']==250:
            ax.text(.5,.92,'a = b = c = 250: identical-policy comparison',
                    transform=ax.transAxes,ha='center',fontsize=9)
    finish(fig, 'locked_policy_effects')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, ex in zip(axes, ['A', 'B']):
        resample = data['experiments'][ex]['locked']['development_resampling']
        frequencies = resample.get('selection_frequencies', {})
        ticks = sorted({int(t) for name in ['a', 'b'] for t in frequencies.get(name, {})})
        for shift, name, q in [(-.18, 'a', 'production'), (.18, 'b', '5k')]:
            ax.bar([i+shift for i in range(len(ticks))], [frequencies.get(name, {}).get(str(t), 0) for t in ticks],
                   width=.35, label=q, color=COLORS[q])
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set(ylim=(0, 1), xlabel='Selected timestep', ylabel='Selection frequency',
               title=f'{ex}: development log resampling')
        ax.legend(frameon=False)
    finish(fig, 'development_selection_stability')
    next_rows = sorted(data['next50']['diagnostic']['scenes'], key=lambda r: r['D_s'])
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(next_rows)), [r['D_s'] for r in next_rows],
            color=['#D47B24' if r.get('log_independent_of_main34') else '#2471A3' for r in next_rows])
    ax.set_yticks(range(len(next_rows)), [f'{r["scene"]}  (best={r["best_tau_posthoc"]})' for r in next_rows])
    ax.set(xlabel='D_s = LPIPS(250) - minimum scene LPIPS', title='Next50: production-only, posthoc scene opportunity')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#2471A3',label='Log shared with main34'),
                       Patch(color='#D47B24',label='Log independent of main34')],
              loc='lower right',frameon=False)
    finish(fig, 'next50_250_opportunity')
    return outputs


def curves_table(rows, candidates):
    output = []
    for tau in candidates:
        output.append([tau] + [num(global_metric(rows, q, metric, tau), 4 if metric == 'psnr' else 6)
                               for q in QUALITY for metric in METRICS])
    return table(['τ', 'prod LPIPS↓', 'prod PSNR↑', 'prod SSIM↑', '5k LPIPS↓', '5k PSNR↑', '5k SSIM↑'], output)


def local_coverage(block, split='test', grid='fine'):
    rows = block[f'{split}_{grid}_scene']
    result = []
    for q in QUALITY:
        selected = [r for r in rows if r['version'] == q and r['tau'] == 250]
        total = sum(r['n_exposures'] for r in selected)
        for region in ['background', 'asset']:
            n = sum(r[region + '_lpips_n_exposures'] for r in selected)
            valid = [r for r in selected if r[region + '_lpips'] is not None]
            scores=[]
            for tau in [250] + [block['test']['locked_selection'][key] for key in ['a','b','c']]:
                at_tau=[r for r in rows if r['version']==q and r['tau']==tau and r[region+'_lpips'] is not None]
                if sum(r[region+'_lpips_n_exposures'] for r in at_tau) != n:
                    raise ValueError('Regional candidate coverage changed')
                scores.append(num(fmean(r[region+'_lpips'] for r in at_tau)) if at_tau else '缺失')
            result.append([q, region, f'{int(n)}/{int(total)}', f'{len(valid)}/{len(selected)}', *scores])
    return result


def report_text(sources, data, root):
    a, b = (data['experiments'][ex] for ex in ['A', 'B'])
    at = a['test']; chosen = at['locked_selection']; effects = at['fixed_strategy_effects']
    ai = {r['version']: r for r in a['all_coarse_input']}
    p = data['pair_audit']; next_diag = data['next50']['diagnostic']
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    parts = ['# DiffusionHarmonizer 重建质量与时间步实验结果', f'生成时间：{stamp}。',
        '**结论：在冻结模型和预登记七点网格下，production 与 5k 的整体最佳时间步均为 250，当前主实验没有提供分版本自适应选步的收益证据；Next50 显示的跨场景差异应单独研究。**',
        f'1. 在全 34 场景的 A 原始输入上，production−5k 的场景等权 PSNR 差为 **{num(ai["production"]["psnr"]-ai["5k"]["psnr"],4)} dB**，5k−production 的 LPIPS 差为 **{num(ai["5k"]["lpips"]-ai["production"]["lpips"])}**。',
        f'2. A 最终开发选择为 production **{chosen["a"]}**、5k **{chosen["b"]}**，带符号位移 **{chosen["signed_tau_shift"]}**。这是所评估网格上的选择；其重采样频率、近最优范围和测试事后最低点在下文分开报告。',
        f'3. A 旧测试场景确认的交叉使用代价为 production **{num(effects["E_prod"])}**、5k **{num(effects["E_5k"])}** LPIPS；分版本策略相对开发最佳统一值的收益为 **{num(effects["gain_vs_joint"])}（{pct(effects["relative_gain_vs_joint"])}）**。正值表示专用策略降低 LPIPS，负值表示增加。',
        f'4. Next50 的 250 在 **{next_diag["250_exact_optimal_count"]}/{next_diag["n_scenes"]}** 个场景精确最优。它是 production 单版本的场景诊断；长序列是已有场景的时间扩展。二者的独立 log 和重叠范围见下文。',
        '## 1. 固定协议与数据覆盖',
        'Harmonizer 和 VAE 全冻结，history=0、batch=1；1024×576 RGB LANCZOS、BF16 推理、FP32 指标。每个候选从同版本原始输入独立开始，一次扩散主干前向。A 输入为未编辑 target，B 输入为回插 input；两者均与同曝光实拍 gt 比较。全图 VGG LPIPS 用于开发选步，PSNR/SSIM 同时报告。',
        '统计依次为：同物理曝光内编辑变体平均 → 场景内曝光平均 → 场景等权 → 比较策略时两个版本等权。开发集选 a/b/c，确认阶段固定策略；全 34 场景汇总含 train/val/test，仅作描述，不作为额外独立确认。',
        f'匹配源组 **{p["source_inventory"]["matched_groups"]:,}**，配对记录 **{p["source_inventory"]["matched_rows"]:,}**。A 去重清单、B 可见编辑清单及其独立计数如下。',
        table(['清单', '记录', '物理曝光', '场景', 'log'], [[name, p['outputs'][f'manifests/{name}.jsonl']['rows'],
               p['outputs'][f'manifests/{name}.jsonl']['physical_exposures'], p['outputs'][f'manifests/{name}.jsonl']['scenes'],
               p['outputs'][f'manifests/{name}.jsonl']['logs']] for name in ['A_all', 'B_visible', 'B_zero', 'B_one_sided']]),
        'scene-0019 按 raw_train 恢复历史 train 身份，曾因回插资产朝向错误被人工筛除，不能视作未阅确认。开发 4 场景只有 3 个 log；旧测试 4 场景、4 个 log，已经在历史实验中观察过。所有重采样区间均是少量 log 下的描述性敏感性，不能据此声称大规模独立显著性。',
        '## 2. 表一：修复前质量与覆盖']
    quality_rows = []
    for ex, block in data['experiments'].items():
        for split in ['all', 'val', 'test']:
            for row in block[split + '_coarse_input']:
                quality_rows.append([ex, SPLIT[split], row['version'], int(row['n_exposures']),
                                     int(row['n_scenes']), int(row['n_logs']),
                                     num(row['lpips']), num(row['psnr'], 4), num(row['ssim'])])
    parts += [table(['实验', '范围', '版本', '曝光', '场景', 'log', '输入 LPIPS↓', '输入 PSNR↑', '输入 SSIM↑'], quality_rows),
              '这里直接用未经 Harmonizer 修复的渲染输入与实拍 GT 评分；没有使用旧长序列原分辨率均值代替本表。所有符合配对身份的曝光均保留，包括 5k 接近或优于 production 的情况。',
              '![各场景输入质量差](reports/figures/raw_input_quality_by_scene.png)',
              '图：每个场景修复前 production−5k 的 PSNR 差；正值表示该场景 production 平均 PSNR 更高，包含全部研究划分，不能按正负筛样本。',
              '## 3. 表二：完整七点曲线与开发加密']
    for ex, block in data['experiments'].items():
        parts += [f'### {ex}：原始七点', f'**开发集：**\n\n{curves_table(block["val_coarse_global"], GRID)}',
                  f'**旧测试场景确认：**\n\n{curves_table(block["test_coarse_global"], GRID)}']
        fine = block['test']['grid']; extra = sorted(set(fine)-set(GRID))
        parts.append(f'最终评估网格：`{fine}`。开发触发追加候选：`{extra}`。两版本共用候选，原七点保留。')
        if extra:
            parts += [f'**追加候选的开发分数：**\n\n{curves_table(block["val_fine_global"], extra)}',
                      f'**同一追加候选的确认分数：**\n\n{curves_table(block["test_fine_global"], extra)}']
        parts += [f'![{ex} 开发与确认曲线](reports/figures/{ex}_development_test_curves.png)',
                  '图：上排开发、下排旧测试场景确认；曲线连接已评估候选，连线不表示未评估时间步的实测结果。虚线标记官方 250。']
    parts += ['![全场景七点描述曲线](reports/figures/all_scene_coarse_curves.png)',
              '图：全 34 场景、原七点、场景等权的描述性曲线；包含开发与训练场景，不用于重新选择确认策略。',
              '### A/B 在相同曝光上的对照',
              f'A 同曝光复核覆盖 {data["same_support"]["n_exposure_versions"]//2:,} 个物理曝光，B 确认覆盖 {b["test"]["n_exposure_versions"]//2:,} 个物理曝光。两者都使用 B 可见编辑曝光支持；B 先合并同曝光变体。',
              '![同曝光 A/B 曲线](reports/figures/A_B_same_exposures.png)',
              '图：固定为原七个共同候选，比较未编辑与回插后的两版本响应。A/B 的独立开发加密网格可能不同，图中未拼接各自独有候选。',
              '## 4. 表三：最佳点、近最优范围与策略实际代价']
    selections = []
    for ex, block in data['experiments'].items():
        for stage, report in [('原七点', block['test_coarse']), ('最终网格', block['test'])]:
            z = report['locked_selection']
            selections.append([ex, stage, z['a'], z['b'], z['c'], z['signed_tau_shift'],
                               z['absolute_tau_shift'], z['signed_grid_displacement'], num(z['signed_effective_u_shift'])])
    parts += [table(['实验', '网格', 'a: prod', 'b: 5k', 'c:统一', 'b−a', '|b−a|', '网格档位差', '有效 u 差'], selections),
              '档位差相对于该行所用网格；原七点不等距。有效条件 u=τ/(1000+τ)。未预设统一“大幅移动”阈值。',
              'A/B 均未触发预登记的局部加密。A 开发集中 350 相对 250 的 LPIPS 差为 production 0.002988、5k 0.001896，都超过相邻近似并列触发值 0.001；两版粗网格最低点相同。因此本轮结论限于七个已评估点，不能排除 175–350 内未测位置的细微差异。',
              '### 近最优候选与事后最低点']
    near_rows=[]
    for ex, block in data['experiments'].items():
        for role, report in [('开发', block['locked']), ('确认事后描述', block['test'])]:
            for q in QUALITY:
                c = curve(report, q); minimum=min(c.values());ties=[t for t in sorted(c) if c[t]==minimum]
                for epsilon, values in report['near_optimal_sets'][q].items():
                    near_rows.append([ex, role, q, ','.join(map(str,ties)), epsilon, ','.join(map(str,values))])
    parts += [table(['实验', '数据角色', '版本', '精确最低点（全部并列）', 'ε LPIPS', '近最优集合'], near_rows),
              '四个 ε 是预登记的绝对 LPIPS 敏感性值，不是经过验证的实际应用阈值；所有值一并展示。确认数据自身最低点只作事后描述，不回写 a/b/c。',
              '![开发选择稳定性](reports/figures/development_selection_stability.png)',
              '图：对整个 log 成组重采样，每次重新选择 a/b。只有 3 个开发 log，频率说明当前样本敏感性，不等于新场景泛化概率。']
    resampling_rows=[]
    for ex,block in data['experiments'].items():
        rs=block['locked']['development_resampling']
        for name,q in [('a','production'),('b','5k')]:
            f=rs['selection_frequencies'][name]
            resampling_rows.append([ex,q,pct(f.get('250',0)),pct(f.get('350',0))])
    parts += [table(['实验','版本','开发log重采样选250','选350'],resampling_rows),
              'A 的 5k 最优标签比 production 更受开发场景构成影响：25.25% 的开发重采样选到350；重采样位移为0的比例78.05%、为+100的比例21.95%。这些结果描述少量开发log的敏感性，不能解释为已证实的测试泛化收益。']
    for ex, block in data['experiments'].items():
        report=block['test']; e=report['fixed_strategy_effects'];s=report['locked_selection']
        parts += [f'### {ex} 的锁定四格交叉表', table(['确认输入', f'使用 a={s["a"]}', f'使用 b={s["b"]}', '本版本专用值净收益'],
                    [[r['version'],num(r['lpips_at_a']),num(r['lpips_at_b']),num(e['E_prod' if r['version']=='production' else 'E_5k'])] for r in report['cross_table']]),
                  'production 净收益为 L(b)−L(a)，5k 净收益为 L(a)−L(b)。正值支持各自专用值，负值表示该版本在确认数据中更偏好另一值。']
    policy_rows=[]
    for ex, block in data['experiments'].items():
        e=block['test']['fixed_strategy_effects']
        policy_rows.append([ex,num(e['dedicated_lpips']),num(e['joint_fixed_lpips']),num(e['official250_lpips']),
                            num(e['gain_vs_joint']),pct(e['relative_gain_vs_joint']),num(e['gain_vs_250']),pct(e['relative_gain_vs_250'])])
    parts += [table(['实验', '分版本 LPIPS', '统一 c LPIPS', '固定250 LPIPS', '相对 c 绝对收益', '相对 c 比例', '相对250收益', '相对250比例'],policy_rows),
              '![锁定策略效果](reports/figures/locked_policy_effects.png)',
              '图：点为确认场景等权效应；线为保持版本/候选绑定的整 log 配对重采样 95% 百分位区间。正值表示 LPIPS 降低。本轮 a=b=c=250，因此交换代价、策略收益及其[0,0]区间是同一策略相减的结构性零；这不证明不同时间步等价，也不构成宽谷底的统计证据。',
              '### 逐场景稳定性与逐图上限']
    per_scene=[];oracle=[]
    for ex, block in data['experiments'].items():
        for r in block['test']['per_scene_effects']:
            per_scene.append([ex,r['scene'],r['log_token'][:8],num(r['E_prod']),num(r['E_5k']),num(r['gain_vs_joint']),num(r['gain_vs_250'])])
        for r in block['test']['coarse_gt_exposure_oracle']:
            oracle.append([ex,r['version'],num(r['coarse_per_exposure_oracle_lpips']),num(r['evaluated_grid_per_exposure_oracle_lpips']),
                           num(r['locked_version_policy_lpips']),num(r['evaluated_grid_oracle_gain_vs_locked_version_policy']),pct(r['relative_evaluated_grid_oracle_gain_vs_locked_version_policy'])])
    parts += [table(['实验','场景','log前缀','prod交换收益','5k交换收益','分版本 vs c','分版本 vs250'],per_scene),
              table(['实验','版本','七点逐曝光oracle','最终网格oracle','锁定版本策略','最终网格oracle额外收益','额外比例'],oracle),
              '逐曝光 oracle 使用真实 GT，先合并编辑变体再挑选时间步，是当前候选集合上的事后上限。分版本策略收益说明版本条件是否有用；版本内部 oracle 余量说明逐图判断可能还有多少空间，均不能证明输入图像能够准确预测该选择。',
              '逐一移除场景/log 的敏感性与完整区间保存在各实验 `test_fine_report.json`；不得用数千相邻曝光充当数千独立确认。',
              '## 5. 表四：Next50 的固定 250 跨场景机会损失',
              'Next50 采用 production 回插 input→实拍 gt，只有一个重建版本。D_s=L_s(250)−minτ L_s(τ)，为整个场景统一换步的 GT 事后上限；不代表可部署预测器收益。',
              table(['场景','曝光','log独立于主34','输入LPIPS','250 LPIPS','事后最佳τ','D_s','相对D_s'],
                    [[r['scene'],r['n_exposures'],'是' if r.get('log_independent_of_main34') else '否',num(r['input_lpips']),num(r['lpips_250']),r['best_tau_posthoc'],num(r['D_s']),pct(r['relative_D_s'])] for r in next_diag['scenes']]),
              table(['ε LPIPS','250在容差内场景数','总场景数'],[[k,v,next_diag['n_scenes']] for k,v in next_diag['250_within_epsilon_counts'].items()]),
              '![Next50机会损失](reports/figures/next50_250_opportunity.png)',
              '图：橙色为 log 与主 34 场景独立的场景，蓝色为共享 log。17 场景实际属于 8 个 log，其中 7 个与主数据共享；只有 scene-0041/0043 来自同一个独立 log，不能声称 17 次独立外部确认。绝对输入/输出质量与 D_s 分开看，单例不能推成昼夜或天气规律。',
              '场景等权的事后换步机会损失平均为0.005766 LPIPS，相对固定250的整体均值约1.838%；这是使用GT为整场景事后选步的上限，不是可部署判断器成绩。其中scene-0029和0060虽然从250换100改善较大，100的LPIPS仍高于原始输入，说明相对250改善并不自动表示优于不修复。',
              '## 6. B 的可靠背景、资产局部与语义敏感性',
              table(['版本','区域','有效曝光/总曝光','有效场景/总场景','250局部LPIPS','a局部LPIPS','b局部LPIPS','c局部LPIPS'],local_coverage(b)),
              '两版共同支持区域外选固定背景裁剪，缺少可靠裁剪时指标保留缺失。局部均值仅覆盖上表有效曝光和场景，不能解释成全图或全数据集质量。资产裁剪与实拍对象可能存在生成外观差异，其 GT 误差只作参考。',
              f'已知语义问题共有610条B变体，分布为train529、val81、test0。确认集没有该标签，因此排除后仍为 {data["semantic_clean"]["n_manifest_rows"]} 条变体、{data["semantic_clean"]["n_exposure_versions"]//2} 个曝光，不能把未发生筛除的重复结果当作额外稳健性证据。终审另用已有指标做纯CPU开发子集诊断：去掉81条后剩 {data["semantic_clean_val"]["n_manifest_rows"]} 条变体、{data["semantic_clean_val"]["n_exposure_versions"]//2} 个曝光，两版子集事后最低点仍均为250。该诊断保留原选择锁，未改变任何测试策略；筛除依据是历史标签。',
              '## 7. 零可见与单侧可见补充']
    zero=data['zero_edit_supplement']
    zero_rows=[]
    for r in zero['curves']:
        if r['split']=='all' and str(r['tau']) in ('input','250'):
            zero_rows.append([r['cohort'],r['version'],r['tau'],r['n_records'],r['n_exposures'],num(r['lpips']),num(r['psnr'],4),num(r['ssim'])])
    parts += [table(['子集','版本','τ','记录','曝光','LPIPS','PSNR','SSIM'],zero_rows),
              f'逐字节相同输入/GT的结果复用不新增主干前向（{zero["reuse_dit_calls"]} 次），复用候选数 {zero["reused_candidates"]:,}；非一致零可见输入实际候选调用 {zero["actual_nonidentical_candidate_calls"]:,}，单侧可见实际候选调用 {zero["actual_one_sided_candidate_calls"]:,}。完整七点见 `reports/zero_edit_supplement/curves.csv`。这些记录不混入 B_visible 主表。',
              '## 8. 连续长序列的同帧复核',
              '本阶段保持 history=0，采用外部开发集已锁定时间步，仅比较同帧 5k/30k×none/multi。没有在长序列上重新选策略，也没有引入历史反馈。']
    long=data['longseq'];cov=long['coverage']
    parts += [table(['划分','物理曝光','场景','log','可见回插曝光','零可见曝光','与旧test曝光重叠'],
                    [[s,cov[s]['physical_exposures'],cov[s]['scenes'],cov[s]['logs'],cov[s]['visible_edit_exposures'],cov[s]['zero_visible_exposures'],cov[s]['old_test_overlap_exposures']] for s in ['train','test','all']]),
              f'外部锁定候选：`{long["locked_taus"]}`。930 个物理曝光不因四条件成为 3,720 个独立场景样本。695 个测试曝光来自既有 3 个场景，其中 254 个与原 DH test 重叠；scene-1081 的 235 个曝光属于训练案例。',
              '**本轮长序列只运行了250。** 原因是外部A/B锁定的a、b、c全为250，候选并集只有一个值。因此长序列只提供固定策略在四条件下的质量结果，不能证明250在长序列上最优，也不能独立验证最佳点是否移动。']
    long_rows=[]
    for item in long['cohorts']:
        if item.get('status') not in ('complete','passed') or not item.get('effects'):
            continue
        if item['split'] not in ('train','test') or item['cohort'] not in ('all','visible_edit_exposures'):
            continue
        for q in ('30k','5k'):
            values={p['policy']:p for p in item['policy_scores'] if p['version']==q}
            inp,out=values['input'],values['official250']
            long_rows.append([item['split'],item['edit_mode'],item['cohort'],q,item['n_exposures'],
                              num(inp['lpips']),num(out['lpips']),num(out['psnr'],4),num(out['ssim'])])
    if not long_rows:
        raise ValueError('Longseq summary contains no complete effect cohorts')
    parts += [table(['划分','编辑模式','曝光子集','版本','曝光','输入LPIPS','250 LPIPS','250 PSNR','250 SSIM'],long_rows),
              '同一可见回插曝光上 none/multi 响应差值另见 `reports/longseq/summary.json` 的 `same_visible_exposure_mode_comparison`；完整每条件候选指标见 `curves.csv`。无对象帧保留真实时间位置，但不能作为独立编辑证据重复计数。',
              '## 9. 结论边界与复算入口',
              '5k 是重新初始化训练的重建版本，production 来自另一既有训练运行；本实验检验实测质量不同的版本是否改变时间条件偏好。当前渲染源代码和配置核验未发现 A 的分辨率或原生 CNN 背景分支被替换，但历史整体代码 SHA 未完整恢复成逐文件执行环境。不能单独把差异因果归于同一训练轨迹的步数。',
              '本轮主实验显示：输入质量确有显著数值差距，但两版七点最低位置相同，分版本策略也与统一250相同。逐曝光GT上限仅约0.51%–0.80%，当前证据不足以把按production/5k分路作为具有明显收益的新模块。Next50存在100/175更优的场景，为后续预先划分、独立log上的跨场景条件研究提供线索；现有结果尚未验证输入判断分支的可预测性。',
              '当前未训练判断分支、重训 Harmonizer 或引入多专家。本轮没有新增 FID；既有 FID 数值属于其他输入集合，未填入本表。',
              '- [统计预登记](audit/统计预登记.md)\n- [配对审计](audit/pair_audit.json)\n- [渲染与入口复核](audit/renderer_version_review.md)\n- [A 确认原始分析](reports/A/test_fine_report.json)\n- [B 确认原始分析](reports/B/test_fine_report.json)\n- [Next50 逐场景分析](reports/next50/all_coarse_next50.json)\n- [长序列分析](reports/longseq/summary.json)\n- [本报告与图表来源哈希](reports/artifact_manifest.json)']
    if data.get('visuals'):
        parts += ['## 少量实际视觉对照',
                  '以下为依据预定指标规则选出的少量案例；选择本身是事后展示，不能代替全量统计。重跑图像均须与原评测预测像素 SHA 对应，图中并列输入、候选与实拍 GT。详见[视觉对照说明](reports/visual_cases.md)。']
        for case in data['visuals']['cases']:
            panel=sources.path(case['panel'])
            relative=panel.relative_to(root).as_posix()
            parts += [f'**案例 {case["index"]}，实验 {case["experiment"]}：{case["label"]}。** 相对统一 c 的该案例配对收益 {num(case["gain_vs_joint"])} LPIPS；key=`{case["key"]}`。',
                      f'![案例 {case["index"]}]({relative})']
            if case.get('asset_panel'):
                relative=sources.path(case['asset_panel']).relative_to(root).as_posix()
                parts += [f'共同资产上下文裁剪坐标：`{case["asset_box"]}`。两版使用相同坐标；资产外观与实拍可能不同，局部 LPIPS 仅作参考。',
                          f'![案例 {case["index"]}共同资产裁剪]({relative})']
    return '\n\n'.join(parts)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();root=args.root.resolve()
    try:
        sources,data=load_all(root)
        # Materialize text first so schema errors cannot produce a plausible partial report.
        content=report_text(sources,data,root)
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(json.dumps({'status':'sources_incomplete_or_invalid','error':str(error),'report_written':False},ensure_ascii=False))
        raise SystemExit(2) from error
    if args.check_only:
        print(json.dumps({'status':'sources_valid','sources':len(sources.used),'report_written':False},ensure_ascii=False))
        return
    outputs=make_plots(root,data)
    report=root/'实验结果报告.md';tmp=report.with_suffix('.md.tmp');tmp.write_text(content);tmp.replace(report)
    outputs.append(report)
    artifact={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
              'generator':str(Path(__file__).resolve()),'generator_sha256':sha(__file__),
              'sources':sources.used,'outputs':{str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in outputs},
              'scope':'Report and figure source consistency; does not replace complete scan integrity verification.',
              'metrics':'LPIPS scene-equal primary; PSNR/SSIM secondary; missing region metrics retain coverage.',
              'no_model_inference':True,'no_synthetic_values':True}
    path=root/'reports/artifact_manifest.json';tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(artifact,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
    print(json.dumps({'status':'complete','report':str(report),'figures':len(outputs)-1,'source_files':len(sources.used)},ensure_ascii=False))


if __name__=='__main__':
    main()
