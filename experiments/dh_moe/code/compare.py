"""Paired scene-level comparisons and fixed/blind visual artifacts."""
import csv
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common import ROOT,save_json
from provenance import validate_evaluation

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def main():
    base=ROOT/'runs/evaluation/test';methods=('B0','B1','B2','B3')
    for method in methods:validate_evaluation(ROOT,'test',method)
    validate_evaluation(ROOT,'val','B3')
    validate_evaluation(ROOT,'val','B3_mean')
    tables={m:{r['id']:r for r in read(base/m/'per_image.csv')} for m in methods}
    ids=set(tables['B0']);assert all(set(t)==ids for t in tables.values())
    scenes=sorted({r['scene'] for r in tables['B0'].values()})
    deltas=[]
    for scene in scenes:
        sample_ids=[i for i in ids if tables['B0'][i]['scene']==scene]
        row=dict(scene=scene,frames=len(sample_ids))
        for method in ('B0','B1','B2'):
            row['B3_minus_'+method]=float(np.mean([float(tables['B3'][i]['lpips'])-float(tables[method][i]['lpips']) for i in sample_ids]))
        deltas.append(row)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    with (out/'scene_deltas.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(deltas[0]));writer.writeheader();writer.writerows(deltas)
    summary={m:json.loads((base/m/'summary.json').read_text()) for m in methods}
    changes={m:dict(lpips_delta=float(np.mean([r['B3_minus_'+m] for r in deltas])),wins=sum(r['B3_minus_'+m]<0 for r in deltas),scenes=len(scenes)) for m in ('B0','B1','B2')}
    if len(scenes)>=8:
        rng=np.random.default_rng(42)
        for method in changes:
            values=np.array([r['B3_minus_'+method] for r in deltas]);sample=rng.choice(values,(10000,len(values)),replace=True).mean(axis=1)
            changes[method]['scene_bootstrap_95_ci']=np.percentile(sample,[2.5,97.5]).tolist()
    val=ROOT/'runs/evaluation/val'
    v={r['id']:r for r in read(val/'B3/per_image.csv')};mean={r['id']:r for r in read(val/'B3_mean/per_image.csv')}
    assert set(v)==set(mean)
    intervention=[]
    for scene in sorted({r['scene'] for r in v.values()}):
        keys=[k for k,r in v.items() if r['scene']==scene]
        intervention.append(dict(scene=scene,mean_gate_minus_adaptive_lpips=float(np.mean([float(mean[k]['lpips'])-float(v[k]['lpips']) for k in keys]))))
    save_json(out/'comparisons.json',dict(test=changes,validation_gate_intervention=intervention,seeds=1,
        confidence='pilot: only four independent test scenes; no frame-level confidence intervals',human_preference='not measured'))
    rows=list(map(json.loads,(ROOT/'audit/test.jsonl').read_text().splitlines()));metadata={r['exposure_id']:r for r in rows}
    fixed=json.loads((ROOT/'audit/eval_visual_ids.json').read_text())
    failures=sorted(ids,key=lambda i:float(tables['B3'][i]['lpips'])-float(tables['B2'][i]['lpips']),reverse=True)[:8]
    mapping={};rng=random.Random(42)
    for category,chosen in [('fixed',fixed),('regressions',failures)]:
        folder=out/category;folder.mkdir(exist_ok=True)
        for key in chosen:
            row=metadata[key]
            sheet=Image.new('RGB',(6*320,210),'white');draw=ImageDraw.Draw(sheet)
            paths=[row['paths']['input']]+[base/m/'images'/f'{key}.png' for m in methods]+[row['paths']['gt']]
            for col,(label,path) in enumerate(zip(('Input',*methods,'GT'),paths)):
                draw.text((col*320+4,2),label,fill='black')
                with Image.open(path) as im:sheet.paste(im.convert('RGB').resize((320,180)),(col*320,25))
            sheet.save(folder/f'{row["scene"]}_{key}.jpg',quality=92)
            roi=tables['B0'][key]['roi']
            if roi:
                box=json.loads(roi);crop_dir=out/'asset_crops'/key;crop_dir.mkdir(parents=True,exist_ok=True)
                w,h=box[2]-box[0],box[3]-box[1]
                crop_sheet=Image.new('RGB',(6*w,h+24),'white');cd=ImageDraw.Draw(crop_sheet)
                for col,(label,path) in enumerate(zip(('Input',*methods,'GT'),paths)):
                    with Image.open(path) as im:
                        crop=im.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS).crop(box)
                        crop.save(crop_dir/f'{label}.png');crop_sheet.paste(crop,(col*w,24))
                    cd.text((col*w+2,2),label,fill='black')
                crop_sheet.save(crop_dir/'comparison.png')
            if category=='fixed':
                order=['B2','B3'];rng.shuffle(order);mapping[key]=dict(A=order[0],B=order[1])
                blind=Image.new('RGB',(4*400,250),'white');bd=ImageDraw.Draw(blind)
                sources=[row['paths']['input'],base/order[0]/'images'/f'{key}.png',base/order[1]/'images'/f'{key}.png',row['paths']['gt']]
                for col,(label,path) in enumerate(zip(('Input','A','B','GT'),sources)):
                    bd.text((col*400+4,2),label,fill='black')
                    with Image.open(path) as im:blind.paste(im.convert('RGB').resize((400,225)),(col*400,25))
                blind_dir=out/'blind';blind_dir.mkdir(exist_ok=True);blind.save(blind_dir/f'{key}.jpg',quality=92)
    save_json(out/'blind_mapping.json',mapping)
    inventory=json.loads((ROOT/'audit/inventory.json').read_text())
    report=['# DiffusionHarmonizer 双专家 pilot 结果','',
        f'使用新版筛查后的 {inventory["selected"]["records"]:,} 条 input→实拍 GT 配对，{inventory["selected"]["scenes"]} 个场景。训练/验证/测试按场景及采集 log 隔离，明确错配见 audit/exclusions.json。',
        '单种子、每组 1,500 更新、有效 batch 8、单帧单步推理。结论限定本次空间质量试验。','',
        '| 方法 | 场景等权 LPIPS ↓ | PSNR ↑ | SSIM ↑ | 延迟中位数 (s) |','|---|---:|---:|---:|---:|']
    for method in methods:
        x=summary[method];q=x['scene_equal'];report.append(f'| {method} | {q["lpips"]:.6f} | {q["psnr"]:.4f} | {q["ssim"]:.6f} | {x["latency_median_seconds"]:.4f} |')
    report+=['','编辑视图与未编辑视图分别按场景等权汇总：','',
             '| 方法 | 编辑视图 LPIPS ↓ | 未编辑视图 LPIPS ↓ | 资产 ROI LPIPS ↓ |',
             '|---|---:|---:|---:|']
    for method in methods:
        x=summary[method];g=x['by_edit_state']
        report.append(f'| {method} | {g["edited"]["scene_equal"]["lpips"]:.6f} | {g["unedited"]["scene_equal"]["lpips"]:.6f} | {x["scene_equal"]["asset_lpips"]:.6f} |')
    report+=['','B3 相对各对照的 LPIPS 差值（负值更好）：']
    for method,x in changes.items():report.append(f'- 对 {method}：{x["lpips_delta"]:+.6f}，改善 {x["wins"]}/{x["scenes"]} 个场景。')
    effect=float(np.mean([r['mean_gate_minus_adaptive_lpips'] for r in intervention]))
    report+=['',f'验证集将 B3 两门值取均值后，LPIPS 改变量为 {effect:+.6f}（正值表示取消相对门控差异后变差）。',
        '', '固定视觉对比见 fixed/，退步候选见 regressions/，同位置原分辨率资产裁剪见 asset_crops/，盲评图见 blind/。尚无人实际盲评，不报告人工偏好率。',
        '测试仅四个独立场景，FID/FVD 不作为本轮依据。未训练时序模块，不能据此宣称时序一致性改善。',
        '延迟在同一块共享 GPU 测量，其他用户负载未受控，不能据此宣称精确加速比；峰值显存包含驻留 LPIPS 网络及 GT。',
        '若 B3 未同时优于 B2 且均值门控干预不能支持分工收益，本轮证据不足以将收益归因于动态专家分工。',
        '本文件为自动生成的数值报告，视觉机制解释需结合实际图像复查。']
    (out/'report.md').write_text('\n'.join(report)+'\n')

if __name__=='__main__':main()
