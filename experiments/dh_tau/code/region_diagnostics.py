"""Auxiliary spatial diagnosis from quantized saved PNGs; no diffusion calls.

The asset context is not an identity-certified GT match. Background means a
fixed tile outside audited edit support, not verified artifact-free background.
Nothing here participates in global or group timestep selection.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
import torch
import lpips
from core import ROOT,GRID,sha,digest,save_json,load_image,metrics

def read(path):return json.loads(Path(path).read_text())

def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def clean_tile(mask_info,asset_box=None):
    refs=[mask_info['visible_pair_mask']]
    for group in mask_info['groups']:
        refs.extend(group['masks'][k] for k in ['native_actor_alpha','unoccluded_asset_alpha','edit_envelope'])
    support=np.zeros((576,1024),dtype=bool)
    for ref in {r['path']:r for r in refs}.values():
        assert sha(ref['path'])==ref['sha256']
        with Image.open(ref['path']) as image:
            m=np.asarray(image.convert('L'))>0
        # Project every positive source-pixel footprint conservatively. A thin
        # edited pixel cannot disappear during nearest-neighbor downsampling.
        ys,xs=np.nonzero(m);h,w=m.shape
        x0=np.minimum(1023,(xs*1024)//w);x1=np.minimum(1023,((xs+1)*1024+w-1)//w-1)
        y0=np.minimum(575,(ys*576)//h);y1=np.minimum(575,((ys+1)*576+h-1)//h-1)
        for yy,xx in [(y0,x0),(y0,x1),(y1,x0),(y1,x1)]:support[yy,xx]=True
    if asset_box is not None:
        x0,y0,x1,y1=asset_box;support[y0:y1,x0:x1]=True
    support=np.asarray(Image.fromarray(support.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(33)))>0
    candidates=[]
    for y in range(0,576,192):
        for x in range(0,1024,256):
            if not support[y:y+192,x:x+256].any():
                candidates.append(((x+128-512)**2+(y+96-288)**2,y,x))
    if not candidates:return None
    _,y,x=min(candidates)
    return [x,y,x+256,y+192]

def crop(tensor,box):
    x0,y0,x1,y1=box
    return tensor[...,y0:y1,x0:x1]

def prepare():
    plan=dict(version=1,code_sha256=sha(__file__),mask_audit_sha256=sha(ROOT/'audit/review_masks.json'),
        core_sha256=sha(ROOT/'code/core.py'),protocol_sha256=sha(ROOT/'audit/protocol.json'),
        test_manifest_sha256=sha(ROOT/'audit/test.jsonl'),grid=GRID,split='test',scope='auxiliary_only',
        pixel_protocol='saved round uint8 PNG converted to float32 [-1,1]; GT LANCZOS1024x576; same LPIPS/PSNR/SSIM implementations',
        asset='existing padded joint bounding box; discrepancy to real GT, identity fidelity not verified',
        background='one clean256x192 grid tile outside conservative pixel-footprint projection of all audited masks AND padded asset bbox, dilated16px; closest center then y,x',
        no_clean_tile='explicit missing; all tau same coverage',selection='none; regional GT preferred tau is a diagnostic, no assembled output')
    dest=ROOT/'audit/region_diagnostic_plan.json'
    if dest.exists():assert read(dest)==plan
    else:save_json(dest,plan)
    return plan

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--report',action='store_true')
    p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1);p.add_argument('--device',default='cuda')
    a=p.parse_args();plan=prepare();out=ROOT/'runs/region_diagnostics';out.mkdir(parents=True,exist_ok=True)
    if a.prepare:return
    manifest=list(map(json.loads,(ROOT/'audit/test.jsonl').read_text().splitlines()))
    if a.report:
        rows=[];frames=[]
        for m in manifest:
            record=read(out/'rows'/f'{m["exposure_id"]}.json');assert record['identity_sha256']==digest(plan)
            assert record['gt_sha256']==m['files']['gt']['sha256']==sha(m['paths']['gt'])
            for tau,item in zip(GRID,record['candidates']):
                source=ROOT/f'runs/single/test/tau_{tau}/rows/{m["exposure_id"]}.json'
                assert item['source_row_sha256']==sha(source)
                assert item['image_sha256']==sha(ROOT/f'runs/single/test/tau_{tau}/images/{m["exposure_id"]}.png')
            rows.extend(record['candidates']);c=record['candidates']
            asset=record['asset_box'] is not None;bg=record['background_box'] is not None
            wa=min(GRID,key=lambda t:(c[GRID.index(t)]['asset_lpips'],t)) if asset else None
            wb=min(GRID,key=lambda t:(c[GRID.index(t)]['background_lpips'],t)) if bg else None
            summary=dict(id=m['exposure_id'],scene=m['scene'],edited=m['edited'],asset_tau=wa,background_tau=wb,
                         asset_box=record['asset_box'],background_box=record['background_box'],both_regions=asset and bg,
                         preferred_tau_differs=(wa!=wb) if asset and bg else None)
            if asset and bg:
                summary.update(asset_regret_using_background_tau=c[GRID.index(wb)]['asset_lpips']-c[GRID.index(wa)]['asset_lpips'],
                               background_regret_using_asset_tau=c[GRID.index(wa)]['background_lpips']-c[GRID.index(wb)]['background_lpips'])
            frames.append(summary)
        report=ROOT/'reports/regions';report.mkdir(parents=True,exist_ok=True)
        write_csv(report/'per_region_candidates.csv',rows);write_csv(report/'paired_region_preferences.csv',frames)
        scenes=[]
        for scene in sorted({r['scene'] for r in frames}):
            part=[r for r in frames if r['scene']==scene and r['both_regions']]
            scenes.append(dict(scene=scene,paired_frames=len(part),disagreement_fraction=float(np.mean([r['preferred_tau_differs'] for r in part])) if part else None,
                asset_regret_using_background_tau=float(np.mean([r['asset_regret_using_background_tau'] for r in part])) if part else None,
                background_regret_using_asset_tau=float(np.mean([r['background_regret_using_asset_tau'] for r in part])) if part else None))
        both=[r for r in frames if r['both_regions']]
        value=dict(plan=plan,total_frames=len(frames),background_covered=sum(r['background_box'] is not None for r in frames),
                   paired_frames=len(both),disagreement_fraction=float(np.mean([r['preferred_tau_differs'] for r in both])) if both else None,
                   per_scene=scenes,no_extra_diffusion=True)
        save_json(report/'summary.json',value);write_csv(report/'per_scene_preferences.csv',scenes)
        lines=['# 区域时间条件偏好诊断','',f'测试{len(frames)}张；可取背景裁剪{value["background_covered"]}张；资产上下文与背景均覆盖{len(both)}张。',
            '本诊断复用量化PNG，不增加扩散前向，也不参与时间步选择。背景区域为全部已审计编辑掩码外、膨胀16像素后完全不相交的固定网格裁剪；不是已证明正确的背景。资产上下文含背景，生成资产与实拍目标身份并未逐帧认证，因此指标是对实拍的区域差异，不是资产保真度。','',
            '|场景|配对帧|最优τ不同占比|资产换用背景τ损失|背景换用资产τ损失|','|---|---:|---:|---:|---:|']
        for r in scenes:
            lines.append(f'|{r["scene"]}|{r["paired_frames"]}|{r["disagreement_fraction"]}|{r["asset_regret_using_background_tau"]}|{r["background_regret_using_asset_tau"]}|')
        lines+=['','最优标签不同要结合跨用时间步的实际损失判断，不能仅由冲突比例证明区域专家有效。没有拼接各区域最优结果作为整图成绩。','完整数值与裁剪坐标见 per_region_candidates.csv 和 paired_region_preferences.csv。']
        (report/'区域诊断.md').write_text('\n'.join(lines)+'\n');print(json.dumps(value,allow_nan=False));return
    masks=read(ROOT/'audit/review_masks.json')['splits']['test'];torch.set_num_threads(2)
    perceptual=lpips.LPIPS(net='vgg').to(a.device).eval().requires_grad_(False)
    with torch.inference_mode():
        part=manifest[a.shard_index::a.shard_count]
        for index,m in enumerate(part):
            sid=m['exposure_id'];dest=out/'rows'/f'{sid}.json'
            if dest.exists():
                saved=read(dest);assert saved['identity_sha256']==digest(plan)
                assert saved['gt_sha256']==sha(m['paths']['gt'])
                for tau,item in zip(GRID,saved['candidates']):
                    assert item['source_row_sha256']==sha(ROOT/f'runs/single/test/tau_{tau}/rows/{sid}.json')
                    assert item['image_sha256']==sha(ROOT/f'runs/single/test/tau_{tau}/images/{sid}.png')
                continue
            nominal=read(ROOT/f'runs/single/test/tau_250/rows/{sid}.json');box=nominal['roi'];bg=clean_tile(masks[sid],box)
            assert sha(m['paths']['gt'])==m['files']['gt']['sha256']
            gt=load_image(m['paths']['gt'])[None].to(a.device);records=[]
            for tau in GRID:
                row=read(ROOT/f'runs/single/test/tau_{tau}/rows/{sid}.json');im=ROOT/f'runs/single/test/tau_{tau}/images/{sid}.png'
                assert sha(im)==row['image_sha256'];pred=load_image(im)[None].to(a.device)
                result=dict(id=sid,scene=m['scene'],edited=m['edited'],tau=tau,image_sha256=row['image_sha256'],
                            source_row_sha256=sha(ROOT/f'runs/single/test/tau_{tau}/rows/{sid}.json'))
                for name,region in [('asset',box),('background',bg)]:
                    result.update({name+'_'+k:v for k,v in metrics(crop(pred,region),crop(gt,region),perceptual).items()} if region else {name+'_'+k:None for k in ['lpips','psnr','ssim']})
                records.append(result)
            save_json(dest,dict(id=sid,identity_sha256=digest(plan),gt_sha256=m['files']['gt']['sha256'],asset_box=box,background_box=bg,candidates=records))
            if (index+1)%25==0:print(json.dumps(dict(shard=a.shard_index,done=index+1,total=len(part))),flush=True)

if __name__=='__main__':main()
