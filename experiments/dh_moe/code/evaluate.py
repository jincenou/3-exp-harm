"""One common pixel/scene/ROI/timing protocol for every method."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
import lpips
from PIL import Image
from torchmetrics.functional.image import structural_similarity_index_measure
from common import ROOT,build,save_json,sha
from experts import load_adapter
from data import Pairs
from checkpoints import ensure_final
from provenance import locked,validate_checkpoint,validate_evaluation

def metrics(pred,gt,perceptual):
    a=pred.float().clamp(-1,1);b=gt.float()
    mse=((a-b)/2).square().mean()
    psnr=float(-10*torch.log10(mse.clamp_min(1e-12)))
    return dict(lpips=float(perceptual(a,b).mean()),psnr=psnr,
        ssim=float(structural_similarity_index_measure((a+1)/2,(b+1)/2,data_range=1.)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True,choices=['B0','B1','B2','B3'])
    p.add_argument('--split',choices=['val','test'],required=True);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--mean-gate',action='store_true');p.add_argument('--limit',type=int)
    a=p.parse_args();assert not a.mean_gate or (a.method=='B3' and a.split=='val')
    identity=locked(ROOT)
    torch.set_num_threads(4)
    label=a.method+('_mean' if a.mean_gate else '')
    out=ROOT/'runs'/'evaluation'/a.split/label
    if a.limit:out=ROOT/'runs'/'eval_smoke'/a.split/label
    out.mkdir(parents=True,exist_ok=True);(out/'images').mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError(out/'summary.json')
    checkpoint=None
    if a.method!='B0':
        assert a.checkpoint is not None
        if not a.limit:
            assert a.checkpoint.resolve()==(ROOT/'runs'/a.method/'final.pt').resolve()
            ensure_final(ROOT,a.method)
        checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        assert checkpoint['method']==a.method
        if not a.limit:validate_checkpoint(ROOT,checkpoint,a.method)
    model,experts=build(a.method)
    if checkpoint is not None:
        load_adapter(model,checkpoint['adapter'])
    for expert in experts.values():expert.mean_gate=a.mean_gate
    dataset=Pairs(ROOT/'audit'/f'{a.split}.jsonl')
    perceptual=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    calls=[0]
    def count(*unused):calls[0]+=1
    model.unet.dit.register_forward_hook(count)
    with torch.inference_mode():
        warm=dataset[0]['source'][None].cuda().to(torch.bfloat16)
        for _ in range(3):
            with torch.autocast('cuda',dtype=torch.bfloat16):model(warm)
        torch.cuda.synchronize()
        rows=[];gate_rows=[]
        for i in range(min(len(dataset),a.limit or len(dataset))):
            sample=dataset[i];metadata=dataset.rows[i]
            source=sample['source'][None].cuda().to(torch.bfloat16);gt=sample['target'][None].cuda()
            torch.cuda.reset_peak_memory_stats();calls[0]=0;torch.cuda.synchronize();start=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(source).squeeze(2)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()
            assert calls[0]==1 and torch.isfinite(pred).all()
            row=dict(id=sample['id'],scene=sample['scene'],camera=sample['camera'],edited=metadata['edited'],
                seconds=elapsed,peak_gpu_bytes=peak,dit_calls=calls[0],**metrics(pred,gt,perceptual))
            input_scores=metrics(sample['source'][None].cuda().squeeze(2),gt,perceptual)
            row.update({'input_'+k:v for k,v in input_scores.items()})
            box=metadata['bbox']
            if box is not None:
                # Same observed mask bounding box for all methods; pad to >=64px.
                x0,y0,x1,y1=np.array(box)*.64
                cx,cy=(x0+x1)/2,(y0+y1)/2
                w,h=max(x1-x0+32,64),max(y1-y0+32,64)
                x0=max(0,min(1024-int(np.ceil(w)),int(cx-w/2)));x1=min(1024,x0+int(np.ceil(w)))
                y0=max(0,min(576-int(np.ceil(h)),int(cy-h/2)));y1=min(576,y0+int(np.ceil(h)))
                region=metrics(pred[...,y0:y1,x0:x1],gt[...,y0:y1,x0:x1],perceptual)
                row.update({'asset_'+k:v for k,v in region.items()});row['roi']=json.dumps([x0,y0,x1,y1])
            else:row.update(asset_lpips=None,asset_psnr=None,asset_ssim=None,roi=None)
            rgb=((pred[0].float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).cpu().numpy()
            Image.fromarray(rgb).save(out/'images'/f'{sample["id"]}.png')
            rows.append(row)
            if a.method in ('B2','B3') and i%100==0:
                for expert in experts.values():expert.collect=True
                with torch.autocast('cuda',dtype=torch.bfloat16):model(source)
                gate_rows.append(dict(id=sample['id'],layers={n:e.stats for n,e in experts.items()}))
                maps=out/'gates';maps.mkdir(exist_ok=True)
                for name,expert in experts.items():
                    values=expert.gate_map.numpy()
                    rgb=np.stack((values[...,0],values[...,1],np.abs(values[...,0]-values[...,1])),axis=-1)
                    Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).resize((640,360)).save(maps/f'{sample["id"]}_{name}.png')
                for expert in experts.values():expert.collect=False
            if (i+1)%50==0:print(json.dumps(dict(method=label,split=a.split,done=i+1,total=len(dataset))),flush=True)
    with (out/'per_image.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    metric_names=['lpips','psnr','ssim','asset_lpips','asset_psnr','asset_ssim','input_lpips','input_psnr','input_ssim']
    scenes=[]
    for scene in sorted({r['scene'] for r in rows}):
        part=[r for r in rows if r['scene']==scene]
        result=dict(scene=scene,count=len(part),edited_count=sum(r['edited'] for r in part))
        for name in metric_names:
            values=[r[name] for r in part if r[name] is not None]
            result[name]=float(np.mean(values)) if values else None
        scenes.append(result)
    with (out/'per_scene.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(scenes[0]));writer.writeheader();writer.writerows(scenes)
    summary=dict(method=label,split=a.split,frames=len(rows),scenes=len(scenes),
        scene_equal={k:float(np.mean([r[k] for r in scenes if r[k] is not None])) for k in metric_names},
        latency_median_seconds=float(np.median([r['seconds'] for r in rows])),
        latency_p95_seconds=float(np.percentile([r['seconds'] for r in rows],95)),
        peak_gpu_bytes=max(r['peak_gpu_bytes'] for r in rows),timing='VAE encode + one DiT + VAE decode; excludes disk, metrics and stats',
        manifest_sha256=sha(ROOT/'audit'/f'{a.split}.jsonl'),checkpoint_sha256=sha(a.checkpoint) if a.checkpoint else None,
        config_sha256=identity['config_sha256'],initial_sha256=identity['initial_sha256'],
        checkpoint_step=checkpoint['step'] if checkpoint else None,diffusion_forward_calls=1,
        checkpoint_source='official Harmonizer pkl + optional adapter',precision='BF16',batch=1,resolution=[576,1024],history_frames=0,
        gpu=str(torch.cuda.get_device_properties(0).uuid),engineering_only=bool(a.limit),
        latency_context='shared server; concurrent external GPU workloads are not controlled',
        memory_scope='includes resident LPIPS evaluator and GT tensor; not model-only memory')
    def edit_summary(edited):
        part=[r for r in rows if r['edited']==edited]
        scene_names=sorted({r['scene'] for r in part})
        return dict(frames=len(part),scenes=len(scene_names),scene_equal={
            name:float(np.mean([np.mean([r[name] for r in part if r['scene']==s]) for s in scene_names]))
            for name in ('lpips','psnr','ssim','input_lpips','input_psnr','input_ssim')})
    summary['by_edit_state']={label:edit_summary(value) for label,value in [('edited',True),('unedited',False)]
                              if any(r['edited']==value for r in rows)}
    save_json(out/'gates.json',gate_rows);save_json(out/'summary.json',summary)
    if not a.limit:validate_evaluation(ROOT,a.split,label)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
