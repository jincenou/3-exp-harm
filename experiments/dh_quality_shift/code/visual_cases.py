"""Four transparent test examples; exact rerenders must match recorded RGB hashes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def prepare():
    cases=[]
    for experiment,manifest in [('A','A_all.jsonl'),('B','B_visible.jsonl')]:
        selection=read(ROOT/'audit'/f'selection_{experiment}.json')
        entries=[json.loads(s) for s in (ROOT/'manifests'/manifest).read_text().splitlines()]
        entries=[r for r in entries if r['split']=='test']
        pool=[]
        for row in entries:
            stem=hashlib.sha256(row['key'].encode()).hexdigest()[:24]
            records={q:read(ROOT/'runs'/experiment/'test/rows'/f'{stem}_{q}.json') for q in row['versions']}
            candidates={q:{v['tau']:v for v in record['candidates']} for q,record in records.items()}
            chosen={'production':selection['a'],'5k':selection['b']}
            gain=sum(candidates[q][selection['c']]['lpips']-candidates[q][chosen[q]]['lpips'] for q in chosen)/2
            pool.append(dict(row=row,records=records,gain=gain))
        if experiment=='A':
            chosen=[]
            for name,key in [('largest_paired_gain',lambda x:(-x['gain'],x['row']['key'])),
                             ('closest_to_no_change',lambda x:(abs(x['gain']),x['row']['key'])),
                             ('smallest_or_negative_gain',lambda x:(x['gain'],x['row']['key']))]:
                candidate=next(x for x in sorted(pool,key=key) if x['row']['key'] not in {c[1]['row']['key'] for c in chosen})
                chosen.append((name,candidate))
        else:
            middle=median(x['gain'] for x in pool)
            chosen=[('median_visible_edit_gain',min(pool,key=lambda x:(abs(x['gain']-middle),x['row']['key'])))]
        for label,item in chosen:
            cases.append(dict(experiment=experiment,manifest=manifest,manifest_sha256=sha(ROOT/'manifests'/manifest),
                              selection_path=str(ROOT/'audit'/f'selection_{experiment}.json'),
                              selection_sha256=sha(ROOT/'audit'/f'selection_{experiment}.json'),
                              selection=selection,label=label,gain_vs_joint=item['gain'],
                              row=item['row'],records=item['records']))
    result=dict(status='selected',selection_rule='Three A test cases: largest gain, nearest zero, smallest gain; one B test case: median gain. Selection is illustrative only.',cases=cases)
    save(ROOT/'audit/visual_cases.json',result)
    print(json.dumps({'status':'selected','cases':len(cases)}))


def render():
    import torch
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from engine import Runner,load_image,rgb_bytes,save_rgb
    plan=read(ROOT/'audit/visual_cases.json')
    runner=Runner();dest=ROOT/'reports/visual_cases';dest.mkdir(parents=True,exist_ok=True)
    receipt=[]
    with torch.inference_mode():
        for index,case in enumerate(plan['cases'],1):
            row=case['row'];sel=case['selection']
            assert sha(ROOT/'manifests'/case['manifest'])==case['manifest_sha256']
            assert sha(case['selection_path'])==case['selection_sha256']
            # Added only for display after final review. These candidates were already
            # scanned; neither sample membership nor development policies are changed.
            taus=sorted({175,250,350,sel['a'],sel['b'],sel['c']})
            identical_policy=sel['a']==sel['b']==sel['c']==250
            label=f'fixed_example_{index}_policies_identical' if identical_policy else case['label']
            fig,axes=plt.subplots(2,len(taus)+2,figsize=(4*(len(taus)+2),5.7),squeeze=False)
            rendered=[];panels_by_version={}
            for i,q in enumerate(['production','5k']):
                source=row['versions'][q];record=case['records'][q]
                for role in ('input','gt'):assert sha(source[role])==source[role+'_sha256']
                inp=load_image(source['input'])[None].cuda();gt=load_image(source['gt'])[None].cuda()
                tensor=inp[:,:,None].to(torch.bfloat16)
                raw=rgb_bytes(inp);reference=rgb_bytes(gt)
                panels=[('Input',raw,record['input_metrics']['lpips'])]
                by_tau={c['tau']:c for c in record['candidates']}
                for tau in taus:
                    pred,event=runner.predict(tensor,tau);rgb=rgb_bytes(pred)
                    digest=hashlib.sha256(rgb.tobytes()).hexdigest()
                    assert digest==by_tau[tau]['prediction_rgb_sha256'],(row['key'],q,tau,'rerender mismatch')
                    path=dest/f'{index:02d}_{q}_tau{tau}.png';save_rgb(rgb,path)
                    rendered.append(dict(version=q,tau=tau,image_path=str(path),image_sha256=sha(path),prediction_rgb_sha256=digest,dit_calls=event['dit_calls']))
                    panels.append((f'tau {tau}',rgb,by_tau[tau]['lpips']))
                panels.append(('Real GT',reference,None))
                panels_by_version[q]=panels
                for j,(name,rgb,value) in enumerate(panels):
                    axes[i,j].imshow(rgb);axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
                    axes[i,j].set_title(name+(f' | LPIPS {value:.4f}' if value is not None else ''))
                    if j==0:axes[i,j].set_ylabel(q,fontsize=13)
            fig.suptitle(f"{case['experiment']} | {row['scene']} | {row['camera']} | {label} | policy gain={case['gain_vs_joint']:.6f}",fontsize=13)
            fig.tight_layout()
            panel=dest/f'{index:02d}_{case["experiment"]}_panel.png'
            fig.savefig(panel,dpi=130,bbox_inches='tight');plt.close(fig)
            item=dict(index=index,experiment=case['experiment'],key=row['key'],label=label,
                      original_selection_label=case['label'],display_taus=taus,
                      policies_identical=identical_policy,gain_vs_joint=case['gain_vs_joint'],
                      panel=str(panel),panel_sha256=sha(panel),images=rendered)
            if case['experiment']=='B':
                box=case['records']['production']['regions']['asset_box']
                assert box==case['records']['5k']['regions']['asset_box'] and box is not None
                x0,y0,x1,y1=box
                fig,axes=plt.subplots(2,len(taus)+2,figsize=(4*(len(taus)+2),5.5),squeeze=False)
                for i,q in enumerate(['production','5k']):
                    record=case['records'][q];by_tau={c['tau']:c for c in record['candidates']}
                    for j,(name,rgb,unused) in enumerate(panels_by_version[q]):
                        value=record['input_metrics']['asset_lpips'] if j==0 else by_tau[taus[j-1]]['asset_lpips'] if 0<j<=len(taus) else None
                        axes[i,j].imshow(rgb[y0:y1,x0:x1]);axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
                        axes[i,j].set_title(name+(f' | ROI LPIPS {value:.4f}' if value is not None else ''))
                        if j==0:axes[i,j].set_ylabel(q,fontsize=13)
                fig.suptitle(f"B | common asset context crop {box} | discrepancy to real GT; generated appearance may differ",fontsize=12)
                fig.tight_layout();asset_panel=dest/f'{index:02d}_B_asset_panel.png'
                fig.savefig(asset_panel,dpi=150,bbox_inches='tight');plt.close(fig)
                item.update(asset_panel=str(asset_panel),asset_panel_sha256=sha(asset_panel),asset_box=box)
            receipt.append(item)
    save(dest/'receipt.json',dict(status='passed',plan_sha256=sha(ROOT/'audit/visual_cases.json'),cases=receipt,
                                exact_recorded_rgb_match=True,metrics_source='original pre-quantization records'))
    lines=['# 四个同曝光视觉对照','',
           '保留原规则选出的三个 A 曝光和一个 B 曝光。本轮 a=b=c=250，所有分版本策略相对统一值的收益都严格为零，原最大/最小/中位规则因此退化为样本 ID 顺序的并列选择。这四例是固定示例，不代表改善/不变/退化分组；策略差为零也不表示模型输入到输出没有变化。',
           '三个 A 示例均来自 scene-0103，仅用于查看同曝光的时间步响应，不构成跨场景代表性样本。跨场景结论依据全量逐场景统计。',
           '每例两行分别为 production 与 5k，共用实拍 GT、分辨率和坐标。终审时为这四个原样例补充已扫描的175和350，显示输入、175、250、350与实拍，以便查看实际时间步响应。补充仅用于展示，没有重选样本或修改开发策略。所有重跑预测的 RGB SHA 与原扫描记录严格一致。',
           '标注 LPIPS 来自原始浮点预测评分；显示图为量化 PNG。B 资产局部对 GT 的差异不能单独等同于生成资产身份保真度。','']
    for item in receipt:
        lines.extend([f"## {item['index']}. {item['experiment']} — {item['label']}",'',
                      f"样本 `{item['key']}`；分版本相对统一值的配对 LPIPS 收益 {item['gain_vs_joint']:.6f}。",'',
                      f"![同曝光全图对照](visual_cases/{Path(item['panel']).name})",''])
        if item.get('asset_panel'):
            lines.extend([f"共同资产上下文坐标：`{item['asset_box']}`。",'',
                          f"![共同资产局部对照](visual_cases/{Path(item['asset_panel']).name})",''])
    (ROOT/'reports/visual_cases.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':'passed','cases':len(receipt)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','render']);args=p.parse_args()
    prepare() if args.phase=='prepare' else render()
