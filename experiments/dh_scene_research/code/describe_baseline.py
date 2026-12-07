"""Describe existing fixed-tau results by provisional scene labels; never select routes."""
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / 'dh_quality_shift'
LABELS = ROOT / 'data/published_scene_labels.csv'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    labels = {r['scene']: r for r in read_csv(LABELS)}
    sources = [LABELS]
    details, groups = [], []
    specifications = (
        ('A', 'production_unedited_reconstruction', 34),
        ('B', 'production_visible_insertions', 34),
        ('next50', 'next50_all_input_views', 17),
    )
    for directory, cohort, expected_scenes in specifications:
        curve_path = OLD / 'reports' / directory / 'all_coarse_scene_curves.csv'
        input_path = OLD / 'reports' / directory / 'all_coarse_input_scene_metrics.csv'
        sources.extend([curve_path, input_path])
        original = {r['scene']: r for r in read_csv(input_path) if r['version'] == 'production'}
        repaired = [r for r in read_csv(curve_path) if r['version'] == 'production' and r['tau'] == '250']
        assert len(repaired) == len({r['scene'] for r in repaired}) == expected_scenes
        buckets = defaultdict(list)
        for row in repaired:
            scene = row['scene']
            raw, label = original[scene], labels[scene]
            assert raw['log_token'] == row['log_token'] == label['log_token']
            assert raw['n_exposures'] == row['n_exposures']
            result = dict(cohort=cohort, scene=scene, log_token=row['log_token'],
                          category=label['candidate_group'], exposures=int(row['n_exposures']))
            for metric in ('lpips', 'psnr', 'ssim'):
                result['input_' + metric] = float(raw[metric])
                result['output_' + metric] = float(row[metric])
                result['delta_' + metric] = float(row[metric]) - float(raw[metric])
            details.append(result)
            buckets[label['candidate_group']].append(result)
        for category, rows in sorted(buckets.items()):
            summary = dict(cohort=cohort, category=category, scenes=len(rows),
                           logs=len({r['log_token'] for r in rows}),
                           exposures=sum(r['exposures'] for r in rows))
            for metric in ('lpips', 'psnr', 'ssim'):
                for prefix in ('input_', 'output_', 'delta_'):
                    key = prefix + metric
                    summary[key] = statistics.mean(r[key] for r in rows)
            summary['lpips_improved_scenes'] = sum(r['delta_lpips'] < 0 for r in rows)
            groups.append(summary)
    for filename, rows in (('baseline_scene.csv', details), ('baseline_groups.csv', groups)):
        with (ROOT / 'data' / filename).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    receipt = dict(status='passed', purpose='Descriptive reuse, not new model or classifier evidence',
                   cohorts=[s[1] for s in specifications], scene_rows=len(details),
                   source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                   exclusions=['No candidate timestep selection', 'No fitting labels or routes to GT scores',
                               'No mixing unedited A, visible-only B and all-view Next50 denominators',
                               'All-scene summaries include previous training/development scenes',
                               'Historical scores do not certify new curated candidate manifests'])
    (ROOT / 'data/baseline_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    lines = ['**已有原版模型结果的场景描述性复核**', '',
             '仅重汇总已保存的冻结 Harmonizer、τ=250 结果，没有重新推理、训练或选择专家。',
             'A 为未编辑重建；B 为双版本均可见编辑子集；Next50 为全部输入视图。三者分别汇总，不能拼成同一评测集。',
             '光照为每场景代表帧的 AI 检查，rain 为原始描述的明确标签；未确认降雨不等于晴天。',
             '汇总覆盖历史训练/验证/测试及Next50诊断场景，属于已有冻结推理结果；不表示全部场景都经过LoRA训练，也不能作为新专家的独立测试成绩。', '',
             '| 数据口径 | 候选类别 | 场景/log | 曝光 | 输入LPIPS | 固定250输出LPIPS | 输出−输入 | 改善场景 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in groups:
        lines.append(f"| {r['cohort']} | {r['category']} | {r['scenes']}/{r['logs']} | {r['exposures']} | {r['input_lpips']:.6f} | {r['output_lpips']:.6f} | {r['delta_lpips']:+.6f} | {r['lpips_improved_scenes']}/{r['scenes']} |")
    lines += ['', '已有误差不同，不等于这些类别需要不同专家；必须看专属专家在留出log上的交叉性能矩阵。',
              '本脚本没有按测试误差、事后最优时间步或相机/场景身份构造分类标签。', '']
    (ROOT / 'data/基线描述.md').write_text('\n'.join(lines))
    print(json.dumps({'status': 'passed', 'scene_rows':len(details), 'groups':groups},ensure_ascii=False))


if __name__ == '__main__':
    main()
