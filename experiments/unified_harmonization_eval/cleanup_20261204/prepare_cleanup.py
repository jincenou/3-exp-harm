"""Freeze an allowlisted cleanup plan; does not remove any files."""
import collections
import gzip
import hashlib
import json
import pathlib

ROOT = pathlib.Path('/mnt/ojc/workplace2')
HERE = pathlib.Path(__file__).parent
inventory = json.loads((HERE/'before_inventory.json').read_text())
rules = {}
def add(path, reason):
    if (ROOT/path).exists():
        rules[path] = reason

for item in inventory['special_files']:
    p = pathlib.Path(item['path'])
    if p.suffix == '.zip' and any(part in {'review','delivery','exports'} for part in p.parts):
        add(str(p), '用户授权删除展示/下载 ZIP；展开版与实验源结果保留')

for name in ['page', 'browser_evidence', 'layout_probe']:
    add('dh_tau/review/20261202_tau_v1/'+name, '被 FID 最终页面取代的旧展示；共享浏览器 runtime 与原验收记录保留')
for name in ['analysis_fixture_cqb0t4fm', 'controlled_fixture', 'controlled_fixture_v2',
             'extended_fixture_l5ujyasv', 'temporal_diagnostics_fixture', 'temporal_fixture',
             'region_rule_checks', 'visual_review']:
    add('dh_tau/cache/'+name, '一次性合成测试/临时视觉检查输出；测试脚本与正式实验保留')
for i in range(1,5):
    add(f'dh_history_rollout/review/development_{i:02d}', '已由 final_v1 替代的开发版展示')
for name in ['development_doccheck', 'development_doccheck_fixture', 'empty_evaluation_fixture',
             'empty_report_fixture', 'synthetic_diagnostic_video', 'synthetic_metric_integration',
             'synthetic_video_integration', 'white_media_compat_probe', 'white_media_preview_v1',
             'instance_plot_preview_v1', 'instance_plot_preview_v2',
             'instance_plot_preview_v3', 'instance_plot_preview_v4', 'visual_failure_review_v1']:
    add('dh_history_rollout/cache/'+name, '可再生开发/兼容性测试/绘图预览，不是正式评测结果')
add('dh_history_rollout/exports/presentation_white_v1', '保留已校正 Mac 兼容性的 presentation_white_download_v1；删除校正前展示')
add('dh_unified_eval/exports/训练基线_历史对照_白底视频图片', '保留 Mac 校正版与原始预测，删除封装修正前展示')
add('dh_scene/archive/val_write_conflict/visuals', '已被完整重评取代的失败验证轮次图片；失败日志、原因及逐样本记录保留')
add('dh_scene/archive/val_analysis_before_metric_export/per_image', '被最终验证分析替代的旧逐图导出；旧汇总和审计保留')
add('dh_scene/visuals/engineering', '训练前工程冒烟展示；正式 val/test 图片与工程验收记录保留')
for name in ['search_files.txt', 'targeted_search_scope.json', 'targeted_search_matches.json']:
    add('unified_harmonization_eval/audit/'+name, '调研时全盘文件名与宽泛匹配临时清单；focused_matches 与调研结论保留')

rows = []
with gzip.open(HERE/'before_files.jsonl.gz', 'rt') as stream:
    for line in stream:
        row = json.loads(line)
        if '__pycache__' in pathlib.Path(row['path']).parts:
            prefix = str(pathlib.Path(row['path']).parent)
            add(prefix, 'Python 自动生成字节码，可直接重建')
        rows.append(row)

def reason_for(path):
    matches = [(p,reason) for p,reason in rules.items() if path == p or path.startswith(p+'/')]
    return sorted(matches, key=lambda x:len(x[0]))[0] if matches else None

selected, kept = [], []
counts = collections.Counter()
for row in rows:
    match = reason_for(row['path'])
    if match:
        row = dict(row, rule=match[0], reason=match[1])
        selected.append(row)
        counts[match[0]] += row['blocks']
    else:
        kept.append(row)
selected_paths = {r['path'] for r in selected}
selected_inodes = collections.Counter((r['device'],r['inode']) for r in selected)
expected_freed = 0
seen = set()
for r in selected:
    key = (r['device'],r['inode'])
    if key not in seen and selected_inodes[key] == r['nlink']:
        expected_freed += r['blocks']
        seen.add(key)

symlinks = [r for r in inventory['symlinks'] if reason_for(str(pathlib.Path(r['path']).relative_to(ROOT)))]
external_retained_links = []
for link in inventory['symlinks']:
    path = pathlib.Path(link['path'])
    if reason_for(str(path.relative_to(ROOT))):
        continue
    if reason_for(str(path.resolve().relative_to(ROOT))) if path.resolve().is_relative_to(ROOT) else False:
        external_retained_links.append(link)
assert not external_retained_links, external_retained_links

with gzip.open(HERE/'planned_deletions.jsonl.gz','wt') as f:
    for row in selected:
        f.write(json.dumps(row, ensure_ascii=False)+'\n')

# Strong content identities for retained source, manifests, protocols, reports and weights.
critical = []
for row in kept:
    path = pathlib.Path(row['path'])
    parts = set(path.parts)
    source = path.suffix in {'.py','.sh','.cjs','.mjs','.js'} and bool(parts & {'code','scripts','tests'})
    weight = path.suffix in {'.pt','.pth','.pkl','.safetensors'} and bool(parts & {'runs','checkpoints','models'})
    data = len(path.parts) >= 3 and path.parts[1] in {'manifests','data','configs'}
    key_json = path.suffix == '.json' and path.name in {'protocol.json','completion.json','completion_audit.json',
                    'final_integrity.json','analysis.json','summary.json','final_delivery_receipt.json',
                    'results_verification.json','holdout_val_inference_verification_v2.json'}
    report = path.suffix == '.md' and (len(path.parts)==2 or 'reports' in parts)
    if source or weight or data or key_json or report:
        h = hashlib.sha256()
        with (ROOT/path).open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):
                h.update(block)
        critical.append({'path':str(path),'bytes':row['size'],'sha256':h.hexdigest()})
(HERE/'protected_sha256.json').write_text(json.dumps(critical,ensure_ascii=False,indent=2)+'\n')
plan = {'rules':rules,'files':len(selected),'logical_bytes':sum(r['size'] for r in selected),
        'estimated_freed_blocks':expected_freed,'selected_symlinks':symlinks,
        'protected_content_files':len(critical),'per_rule_blocks':dict(counts),
        'protected': ['all model/checkpoint files','formal prediction PNG/rows','dataset/GT and source data',
                      'frozen protocols/splits','raw metrics and retained final reports','FID/FVD/flow feature caches',
                      'final pages and selected final media','shared browser/model environments']}
(HERE/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in plan.items() if k not in {'rules','per_rule_blocks','selected_symlinks'}},ensure_ascii=False))
for k,v in sorted(counts.items(),key=lambda kv:-kv[1])[:25]:
    print(f'{v/2**20:8.2f} MiB {k}')
