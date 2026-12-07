"""Build a reproducible partial-seven-column report and LPIPS diagnostics."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import time

from core_metrics import ROOT,save,sha

METRICS=['FID','FVD','FID-A*','LPIPS','DINO','Temporal','Geometry']
DIGITS=[2,2,2,5,5,5,3]
CONDITIONS=[(5000,'none'),(5000,'multi'),(30000,'none'),(30000,'multi')]


def read(path):return json.loads(Path(path).read_text())
def mean(values):return statistics.fmean(values)


def csv_write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def per_frame(label):
    root=ROOT/'results'/label/'lpips';receipt=read(root/'receipt.json')
    if receipt['status']!='complete' or receipt['per_frame_sha256']!=sha(root/'per_frame.json'):
        raise ValueError('Unverified LPIPS records')
    return read(root/'per_frame.json')


def diagnostic(label):
    root=ROOT/'diagnostics'/label;receipt=read(root/'receipt.json')
    if receipt['status']!='complete' or receipt['per_frame_sha256']!=sha(root/'per_frame.json'):
        raise ValueError('Unverified diagnostic records')
    return read(root/'per_frame.json')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    acfg=read(ROOT/'configs/existing_adapters_v2.json')
    adapter_labels=[name+'_step30000_multi' for name in acfg['methods']]
    required=[ROOT/'results'/label/'core_summary.json' for label in adapter_labels]
    required += [ROOT/'diagnostics'/f'{family}_{branch}_step{step}_{edit}_vs_{reference}'/'receipt.json'
        for family in ['official','trained'] for step,edit in CONDITIONS
        for branch,reference in [('restart','gt'),('perturb','gt'),('perturb','clean')]]
    started=time.monotonic()
    while any(not p.exists() for p in required):
        if not args.wait:raise ValueError('Comparison outputs are incomplete')
        if time.monotonic()-started>7200:raise TimeoutError('Comparison still incomplete')
        for queue in ['adapter_queue_v2','diagnostic_queue_v1']:
            state=read(ROOT/'audit'/f'{queue}.json')
            if any(j['status']=='failed' for j in state['jobs']):raise RuntimeError('A comparison job failed')
        time.sleep(15)
    out=ROOT/'reports/shared_v1';out.mkdir(parents=True,exist_ok=False)
    all_summaries={}
    for path in sorted((ROOT/'results').glob('*/core_summary.json')):
        value=read(path)
        if value['protocol_sha256']!=sha(ROOT/'configs/core_metrics_v1.json'):
            raise ValueError('Mixed core metric protocols')
        for metric,expected in value['feature_receipts'].items():
            if sha(path.parent/metric/'receipt.json')!=expected:raise ValueError('Changed feature receipt')
        all_summaries[value['method']]=value
    labels=['trained_A3_step30000_multi']+[f'trained_{a}_step30000_multi' for a in ['A0','A1','A2']]
    labels += [f'official_{a}_step30000_multi' for a in ['A0','A1','A2','A3']]+adapter_labels+['input_A3_step30000_multi']
    baseline=all_summaries['trained_A3_step30000_multi']['metrics']
    names={'trained_A3_step30000_multi':'我们的训练基线（A3 自身历史）','input_A3_step30000_multi':'未经修复输入'}
    for family,prefix in [('trained','我们的训练权重'),('official','官方权重')]:
        for branch,history in [('A0','无历史'),('A1','真实历史诊断'),('A2','原输入历史'),('A3','自身历史')]:
            names.setdefault(f'{family}_{branch}_step30000_multi',f'{prefix} · {branch} {history}')
    for key,title in {'scene_G':'共同 LoRA 微调','scene_G_continue':'共同 LoRA 继续训练','scene_E0':'条件专家 0',
        'scene_E1':'条件专家 1','scene_mean':'条件专家均值','scene_routed':'条件判断路由','scene_permuted':'错配路由对照',
        'moe_B1':'双专家固定混合','moe_B2':'双专家共享空间门控','moe_B3':'双专家独立空间门控'}.items():
        names[key+'_step30000_multi']=title+'（官方底座，单帧）'
    table=[dict(Method=names[label],label=label,**all_summaries[label]['metrics']) for label in labels]
    csv_write(out/'core_table_full_precision.csv',table)
    delta=[]
    for row in table:
        delta.append(dict(Method=row['Method'],label=row['label'],**{m:None if row[m] is None else row[m]-baseline[m] for m in METRICS}))
    csv_write(out/'delta_from_our_baseline_full_precision.csv',delta)
    csv_write(out/'all_conditions_full_precision.csv',[dict(label=label,**v['metrics']) for label,v in all_summaries.items()])
    within=[]
    controls={name:('moe_B1' if name.startswith('moe_') else 'scene_G_continue') for name in acfg['methods']}
    for method,control in controls.items():
        a=all_summaries[method+'_step30000_multi']['metrics'];b=all_summaries[control+'_step30000_multi']['metrics']
        within.append(dict(method=method,control=control,**{m:None if a[m] is None else a[m]-b[m] for m in METRICS}))
    csv_write(out/'within_family_delta.csv',within)
    phase_rows=[];gap_rows=[];reset_rows=[];propagation=[];by_condition=[]
    for family in ['official','trained']:
        for step,edit in CONDITIONS:
            a=per_frame(f'{family}_A0_step{step}_{edit}');b=per_frame(f'{family}_A3_step{step}_{edit}')
            if [r['id'] for r in a]!=[r['id'] for r in b]:raise ValueError('A0/A3 exposure mismatch')
            lookup={r['id']:r for r in b}
            count={scene:sum(r['scene']==scene for r in b) for scene in {r['scene'] for r in b}}
            scene_values=defaultdict(list)
            for x,y in zip(a,b):
                n=count[x['scene']];phase=['early','middle','late'][min(2,(x['position']-4)*3//n)]
                row=dict(family=family,step=step,edit=edit,scene=x['scene'],id=x['id'],position=x['position'],
                    phase=phase,normalized_position=(x['position']-4)/max(1,n-1),lpips_A0=x['lpips'],lpips_A3=y['lpips'],delta=y['lpips']-x['lpips'])
                gap_rows.append(row);scene_values[x['scene']].append(row)
            for scene,part in scene_values.items():
                phase_rows.append(dict(family=family,step=step,edit=edit,scene=scene,
                    **{phase:mean(r['delta'] for r in part if r['phase']==phase) for phase in ['early','middle','late']},
                    all_history=mean(r['delta'] for r in part)))
            reset=diagnostic(f'{family}_restart_step{step}_{edit}_vs_gt')
            current_reset=[]
            for r in reset:
                if r['diagnostic_offset']<4:continue
                delta_value=lookup[r['id']]['lpips']-r['lpips']
                row=dict(family=family,step=step,edit=edit,scene=r['scene'],id=r['id'],
                    offset=r['diagnostic_offset'],position=r['position'],a3_minus_restart=delta_value)
                reset_rows.append(row);current_reset.append(row)
            pert=diagnostic(f'{family}_perturb_step{step}_{edit}_vs_gt')
            dist=diagnostic(f'{family}_perturb_step{step}_{edit}_vs_clean')
            if [r['id'] for r in pert]!=[r['id'] for r in dist]:raise ValueError('Perturbation pairing mismatch')
            current_propagation=[]
            for x,y in zip(pert,dist):
                row=dict(family=family,step=step,edit=edit,scene=x['scene'],id=x['id'],offset=x['diagnostic_offset'],
                    original_history_out_of_queue=x['diagnostic_offset']>=4,lpips_between_outputs=y['lpips'],
                    gt_lpips_change=x['lpips']-lookup[x['id']]['lpips'])
                propagation.append(row);current_propagation.append(row)
            post=[r for r in current_propagation if r['original_history_out_of_queue']]
            by_condition.append(dict(family=family,step=step,edit=edit,
                a3_minus_a0=mean(mean(r['delta'] for r in values) for values in scene_values.values()),
                a3_minus_restart=mean(mean(r['a3_minus_restart'] for r in current_reset if r['scene']==s) for s in scene_values),
                post_queue_lpips=mean(mean(r['lpips_between_outputs'] for r in post if r['scene']==s) for s in scene_values),
                post_queue_gt_change=mean(mean(r['gt_lpips_change'] for r in post if r['scene']==s) for s in scene_values),
                post_queue_nonzero_lpips_frames=sum(r['lpips_between_outputs']>0 for r in post),post_queue_frames=len(post)))
    for filename,rows in [('history_phase_gaps.csv',phase_rows),('history_per_frame_gaps.csv',gap_rows),
        ('restart_paired_lpips.csv',reset_rows),('perturbation_paired_lpips.csv',propagation),('diagnostics_by_condition.csv',by_condition)]:
        csv_write(out/filename,rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),sharey=True)
    for ax,(step,edit) in zip(axes.flat,CONDITIONS):
        for family,color in [('official','#777777'),('trained','#187ca1')]:
            points=[]
            for i in range(10):
                part=[r for r in gap_rows if r['family']==family and r['step']==step and r['edit']==edit and min(9,int(r['normalized_position']*10))==i]
                points.append(mean(mean(r['delta'] for r in part if r['scene']==s) for s in sorted({r['scene'] for r in part})))
            ax.plot([(i+.5)/10 for i in range(10)],points,'o-',label=family,color=color,markersize=3)
        ax.axhline(0,color='#222',linewidth=.8);ax.set_title(f'{step//1000}k / {edit}')
        ax.set_xlabel('Progress after four startup frames');ax.set_ylabel('LPIPS(A3) - LPIPS(A0)');ax.grid(alpha=.18)
    axes[0,0].legend();fig.tight_layout();fig.savefig(out/'history_lpips_gap.png',dpi=180);fig.savefig(out/'history_lpips_gap.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.2))
    for step,edit in CONDITIONS:
        points=[mean(r['lpips_between_outputs'] for r in propagation if r['family']=='trained' and r['step']==step and r['edit']==edit and r['offset']==i) for i in range(48)]
        ax.plot(range(48),points,label=f'{step//1000}k / {edit}')
    ax.axvline(3.5,color='#555',linestyle='--',linewidth=.8);ax.set(xlabel='Frames after local history intervention (zero-based)',ylabel='LPIPS(perturbed output, clean output)')
    ax.grid(alpha=.18);ax.legend();fig.tight_layout();fig.savefig(out/'trained_perturbation_lpips.png',dpi=180);fig.savefig(out/'trained_perturbation_lpips.pdf');plt.close(fig)
    trained=[r for r in by_condition if r['family']=='trained'];old=[r for r in by_condition if r['family']=='official']
    trend={family:sum(r['late']<r['early'] for r in phase_rows if r['family']==family) for family in ['official','trained']}
    best={m:(min if m not in ['DINO','Temporal'] else max)(r[m] for r in table if r[m] is not None)
        for m in METRICS if any(r[m] is not None for r in table)}
    lines=['本轮采用我们自己的 model_3000.pkl 作为训练基线，不要求匹配学长 H1。下表为同一主测试条件（30k、多对象回插）的统一评测阶段结果。',
        '', '**目前完成 FID、FVD、LPIPS；其余四项的精确定义仍缺失，表中“—”表示未测。完整七项评测尚未完成。**', '',
        '三个未出现在这次混合微调中的测试场景，共695个真实曝光；排除各序列前四帧后评价683帧。FVD使用同一36段连续16帧片段。所有图像采用统一保存、缩放和特征提取；LPIPS按场景等权，FID/FVD按固定样本池计算。', '',
        '| Method | FID ↓ | FVD ↓ | FID-A* ↓ | LPIPS ↓ | DINO ↑ | Temporal ↑ | Geometry ↓ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in table:
        cells=[]
        for m,digits in zip(METRICS,DIGITS):
            value=row[m];text='—' if value is None else f'{value:.{digits}f}'
            if value is not None and value==best.get(m):text='**'+text+'**'
            cells.append(text)
        lines.append('| '+row['Method']+' | '+' | '.join(cells)+' |')
    lines+=['', 'A1使用真实历史，只作诊断。粗体表示当前表内该列最低/最高实测值。条件专家和多专家保留原官方底座与已训练适配器；它们与新训练基线的数据和训练方式不同，跨组差异不能全部归因于架构。', '',
        f"新权重四种条件的 LPIPS(A3−A0) 为 {min(r['a3_minus_a0'] for r in trained):.5f}–{max(r['a3_minus_a0'] for r in trained):.5f}；官方权重为 {min(r['a3_minus_a0'] for r in old):.5f}–{max(r['a3_minus_a0'] for r in old):.5f}。新权重的自身历史相关差距较小，但尚不能视为 Self-Rollout 的收益。",
        f"沿用原实验的前/中/后三等分口径，新权重12个场景×条件中有{trend['trained']}个后段差距小于前段；官方权重为{trend['official']}个。该结果不能证明普遍持续累积恶化。",
        f"排除重启后的四个无历史启动帧后，LPIPS(A3−restart) 的场景等权均值范围为 {min(r['a3_minus_restart'] for r in trained):.6f}–{max(r['a3_minus_restart'] for r in trained):.6f}；正值表示重启更好。逐帧曲线与原始值另存，不仅比较一个终点。",
        f"局部扰动图退出历史队列后的44帧×3场景×4条件中，新权重有{sum(r['post_queue_nonzero_lpips_frames'] for r in trained)}/{sum(r['post_queue_frames'] for r in trained)}帧的输出间LPIPS非零。相对GT的变化见诊断CSV；差异传播不自动等于误差增加。", '',
        '相对我们训练基线的七项变化保存在 delta_from_our_baseline_full_precision.csv；同一方法家族内的对照变化在 within_family_delta.csv。原始结果均保留完整精度。', '',
        '本轮只有三个独立场景，FVD的同场景片段也存在相关性。以上为这个固定测试集合上的描述性结果。严格 Self-Rollout B1/B2 尚未启动：纯单帧共同起点和完整训练显存条件仍未满足。']
    (out/'统一评测阶段报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(out/'receipt.json',dict(status='partial_three_of_seven_metrics',methods=len(table),core_protocol_sha256=sha(ROOT/'configs/core_metrics_v1.json'),
        code_sha256=sha(__file__),missing_metrics=['FID-A*','DINO','Temporal','Geometry'],
        history_diagnostics=by_condition,late_gap_smaller_than_early=trend,
        source_summaries={label:sha(ROOT/'results'/label/'core_summary.json') for label in all_summaries},
        artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
    print(json.dumps({'status':'partial_three_of_seven_metrics','report':str(out/'统一评测阶段报告.md'),'methods':len(table)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
