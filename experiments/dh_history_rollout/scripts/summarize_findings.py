#!/usr/bin/env python3
"""Make auditable descriptive tables from a complete metrics report, no decisions.

All absolute aggregates first pool frames within log, then weight logs equally.
Adjacent frames, stages and editing conditions never increase independent n.
"""
import argparse
import csv
import json
import math
import hashlib
from pathlib import Path
from collections import defaultdict
from statistics import mean

MAIN=['input','A0','A1','A2','A3']
METRICS=['lpips','psnr','ssim','twe_l1','residual_change_l1','gt_warp_residual_l1','valid_fraction_of_frame']

def finite(x):
    if x in ['',None]: return None
    value=float(x)
    return value if math.isfinite(value) else None

def csv_read(p):
    with p.open() as f: return list(csv.DictReader(f))

def csv_write(p, data):
    if not data: raise ValueError(f'Empty table {p}')
    with p.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader();writer.writerows(data)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def avg(v):
    v=[x for x in v if x is not None]
    return mean(v) if v else None
def fmt(v,n=6): return 'N/A' if v is None else f'{v:.{n}f}'

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    s=json.loads((a.report/'summary.json').read_text())
    if not s['complete_metric_and_diagnostic_coverage']: raise ValueError('Report is incomplete')
    a.output.mkdir(exist_ok=False,parents=True)
    q=csv_read(a.report/'quality_by_scene_region_phase.csv');t=csv_read(a.report/'temporal_by_scene_region_phase.csv');p=csv_read(a.report/'paired_per_frame.csv');b=csv_read(a.report/'paired_log_bootstrap.csv');d=csv_read(a.report/'diagnostic_summary.csv')
    pools=defaultdict(lambda:defaultdict(list))
    for r in q+t:
        if r['method'] not in MAIN: continue
        for m in METRICS+['lpips_spatial']:
            if m not in r:continue
            v=finite(r[m]);n=int(r[m+'_count'])
            if v is not None and n:pools[(r['research_split'],r['reconstruction_step'],r['edit_mode'],r['method'],r['region'],r['phase'],m)][r['log_token']].append((v,n))
    absolute=[]
    for k,logs in sorted(pools.items()):
        vals=[sum(v*n for v,n in items)/sum(n for _,n in items) for items in logs.values()]
        absolute.append(dict(zip(['split','step','edit','method','region','phase','metric'],k))|{'mean':mean(vals),'independent_logs':len(vals),'frames':sum(n for items in logs.values() for _,n in items)})
    csv_write(a.output/'absolute_log_equal.csv',absolute)
    byscene=defaultdict(list)
    for r in p:
        if r['phase']=='startup' or r['burn_in_finished']!='True':continue
        byscene[(r['research_split'],r['scene'],r['log_token'],r['reconstruction_step'],r['edit_mode'],r['comparison'],r['region'])].append(r)
    paired=[]
    for k,rs in sorted(byscene.items()):
        row=dict(zip(['split','scene','log','step','edit','comparison','region'],k))
        for m in ['lpips','psnr','ssim','lpips_spatial']:
            for phase in ['history','early','middle','late']:
                rr=[r for r in rs if phase=='history' or r['phase']==phase];vv=[finite(r[m]) for r in rr];row[m+'_'+phase]=avg(vv);row[m+'_'+phase+'_frames']=sum(v is not None for v in vv)
        paired.append(row)
    csv_write(a.output/'paired_by_scene.csv',paired)
    selected_diag=[r for r in d if r['comparison']=='perturb_minus_clean'];csv_write(a.output/'perturb_by_scene.csv',selected_diag)
    lines=['# 已测量的描述性结果表','','来源汇总完整性检查通过。下列绝对均值先在各采集 log 内按有效帧汇总，再对 log 等权；三个 test log 与一个 train log 分开。区间仅作小样本描述。这里生成数字，不自动决定因果结论或 B 门槛。','']
    for split in ['val','test','train']:
        if not any(r['split']==split for r in absolute):continue
        lines += [f'## {split}：整图历史阶段（排除前四帧）','','| 重建 / 编辑 | 方法 | LPIPS ↓ | PSNR ↑ | SSIM ↑ | TWE ↓ | 有效比例 |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for step in ['5000','30000']:
            for edit in ['multi','none']:
                for method in MAIN:
                    dd={r['metric']:r['mean'] for r in absolute if (r['split'],r['step'],r['edit'],r['method'],r['region'],r['phase'])==(split,step,edit,method,'full','history')}
                    lines.append(f'| {step} / {edit} | {method} | '+' | '.join(fmt(dd.get(m),2 if m=='psnr' else 5) for m in ['lpips','psnr','ssim','twe_l1','valid_fraction_of_frame'])+' |')
        lines += ['','| 条件 | 对照 | LPIPS 同曝光差 | 95% log bootstrap 描述区间 | PSNR 差 | SSIM 差 | 有效 log |','| --- | --- | ---: | --- | ---: | ---: | ---: |']
        for r in b:
            if r['research_split']==split and r['region']=='full' and r['phase']=='history':
                lines.append(f"| {r['reconstruction_step']} / {r['edit_mode']} | {r['comparison']} | {fmt(finite(r['lpips']))} | [{fmt(finite(r['lpips_low']))}, {fmt(finite(r['lpips_high']))}] | {fmt(finite(r['psnr']))} | {fmt(finite(r['ssim']))} | {r['lpips_independent_logs']} |")
        lines += ['','| 场景 / 条件 | LPIPS(A3−A0) 前 / 中 / 后 | LPIPS(A3−restart) 有效共同后缀 |','| --- | --- | ---: |']
        for r in paired:
            if r['split']==split and r['region']=='full' and r['comparison']=='A3_minus_A0':
                restart=next(x for x in paired if all(x[k]==r[k] for k in ['split','scene','step','edit','region']) and x['comparison']=='A3_minus_restart')
                lines.append(f"| {r['scene']} / {r['step']} / {r['edit']} | "+' / '.join(fmt(r['lpips_'+phase]) for phase in ['early','middle','late'])+f" | {fmt(restart['lpips_history'])} ({restart['lpips_history_frames']} 帧) |")
        lines += ['','| 场景 / 条件 | 离开缓存后最大输出 MAE | MAE / 每反馈步斜率 | 后段 / 前段 MAE | GT LPIPS 平均增量 | 非逐像素一致 / 观察帧 |','| --- | ---: | ---: | --- | ---: | --- |']
        for r in selected_diag:
            if r['research_split']==split:
                lines.append(f"| {r['scene']} / {r['reconstruction_step']} / {r['edit_mode']} | {fmt(finite(r['post_cache_max_output_mae']))} | {fmt(finite(r['post_cache_mae_slope_per_feedback']),9)} | {fmt(finite(r['post_cache_second_half_mae']))} / {fmt(finite(r['post_cache_first_half_mae']))} | {fmt(finite(r['post_cache_gt_lpips_increment']))} | {r['post_cache_nonidentical_frames']} / {r['frames_after_original_leaves_cache']} |")
        lines += ['']
    (a.output/'描述性结果表.md').write_text('\n'.join(lines)+'\n')
    receipt={'source':str(a.report.resolve()),'source_sha256':{p.name:sha(p) for p in a.report.glob('*.csv')},
        'summary_sha256':sha(a.report/'summary.json'),'script_sha256':sha(Path(__file__)),
        'rows':{'absolute':len(absolute),'paired_by_scene':len(paired),'perturb':len(selected_diag)}}
    (a.output/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt['rows']))

if __name__=='__main__':main()
