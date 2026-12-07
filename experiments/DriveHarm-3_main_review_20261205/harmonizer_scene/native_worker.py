"""Full native evaluation; keep every score and a fixed scene/camera visual sample."""
import argparse
import fcntl
import hashlib
import json
import time
import numpy as np
import torch
import lpips
from PIL import Image
from .model import ROOT,CODE,build,read_rows,save_json,sha
from .adapters import load_adapter,set_route
from .trace import SingleStepTrace
from .runtime import ImageRouter,specification,eligible
from harmonizer_rank.native_worker import picture,rgb_tensor,asset_box

def visual_ids(rows):
    groups={}
    for r in rows:groups.setdefault((r['scene'],r['camera']),[]).append(r)
    return {g[i]['pair_id'] for g in groups.values() for i in sorted({len(g)//3,2*len(g)//3})}

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['A0','common','uniform8','uniform16','E0','E1'],required=True)
    p.add_argument('--split',choices=['val','test'],required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4)
    a=p.parse_args();manifest=ROOT/f'data/{a.split}.jsonl';all_rows=read_rows(manifest);rows=all_rows[a.shard::a.shards];keep=visual_ids(all_rows)
    cfg,checkpoint=specification(a.method);out=ROOT/f'native/{a.split}/{a.method}';out.mkdir(parents=True,exist_ok=True)
    handle=(out/f'shard_{a.shard}.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    contract={'method':a.method,'split':a.split,'manifest_sha256':sha(manifest),'checkpoint_sha256':sha(checkpoint) if checkpoint else None,
              'base_sha256':cfg['checkpoint_sha256'],'size_wh':[1024,576],'precision':'original BF16 model, LPIPS FP32',
              'metric':'LPIPS VGG v0.1, unclamped metric on [-1,1] float prediction before PNG quantization',
              'aggregation':'exposure variants mean -> scene mean -> equal scene mean; also log/environment strata',
              'source_sha256':{name:sha(CODE/name) for name in ['native_worker.py','model.py','adapters.py','runtime.py','trace.py']},
              'original_pixel_metric_helpers_sha256':sha(CODE.parent/'harmonizer_rank/native_worker.py'),
              'router_sha256':sha(ROOT/'routing/classifier.npz') if a.method=='E0' else None,'stored_visual_ids':sorted(keep)}
    shared=(out/'protocol.lock').open('w');fcntl.flock(shared,fcntl.LOCK_EX)
    if (out/'protocol.json').exists():
        if json.loads((out/'protocol.json').read_text())!=contract:raise RuntimeError('Native identity changed')
    else:save_json(out/'protocol.json',contract)
    fcntl.flock(shared,fcntl.LOCK_UN);identity=sha(out/'protocol.json')
    torch.set_num_threads(2);model,modules=build(cfg,with_adapter=a.method!='A0')
    if checkpoint:load_adapter(model,eligible(checkpoint)['adapter'])
    if a.method.startswith('E'):set_route(model,int(a.method[-1]))
    model.eval().requires_grad_(False);versions={n:q._version for n,q in model.named_parameters()}
    router=ImageRouter() if a.method=='E0' else None
    metric=lpips.LPIPS(net='vgg',version='0.1').cuda().eval().requires_grad_(False)
    trace=SingleStepTrace(model);started=time.monotonic()
    with torch.inference_mode():
        for i,row in enumerate(rows):
            dest=out/'records'/f"{row['pair_id']}.json"
            if dest.exists():
                note=json.loads(dest.read_text())
                if note['protocol_sha256']!=identity:raise RuntimeError('Score identity changed')
                if note['prediction'] and sha(note['prediction'])!=note['prediction_sha256']:raise RuntimeError('Visual changed')
            else:
                source=rgb_tensor(picture(row,'input'))[None].cuda();gt=rgb_tensor(picture(row,'gt'))[None].cuda();roi=asset_box(picture(row,'mask'))
                choice=router.predict_path(row['input']) if router else None
                trace.reset();tick=time.monotonic()
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(source.to(torch.bfloat16).unsqueeze(2)).squeeze(2)
                torch.cuda.synchronize();elapsed=time.monotonic()-tick;event=trace.result();pred=pred.float().clamp(-1,1)
                if not torch.isfinite(pred).all() or pred.shape!=(1,3,576,1024):raise RuntimeError('Invalid prediction')
                score=float(metric(pred,gt).mean());asset=None
                if roi is not None:
                    x0,y0,x1,y1=roi;asset=float(metric(pred[:,:,y0:y1,x0:x1],gt[:,:,y0:y1,x0:x1]).mean())
                png=None;png_sha=None;pixels=pred[0].add(1).mul(127.5).round().byte().permute(1,2,0).cpu().numpy()
                if row['pair_id'] in keep:
                    png=out/'predictions'/f"{row['pair_id']}.png";png.parent.mkdir(exist_ok=True)
                    tmp=png.with_suffix('.part');Image.fromarray(pixels).save(tmp,format='PNG');tmp.replace(png);png_sha=sha(png)
                note={'pair_id':row['pair_id'],'scene':row['scene'],'log_token':row['log_token'],'camera':row['camera'],
                      'environment':row['environment'],'environment_index':row['environment_index'],'exposure_key':row['exposure_key'],
                      'sample_data_token':row['sample_data_token'],'lpips':score,'asset_lpips':asset,'roi':roi,'seconds':elapsed,'event':event,
                      'prediction':str(png) if png else None,'prediction_sha256':png_sha,'rgb_bytes_sha256':hashlib.sha256(pixels.tobytes()).hexdigest(),
                      'protocol_sha256':identity,'input_sha256':row['files']['input']['sha256'],'gt_sha256':row['files']['gt']['sha256'],'input_router':choice}
                save_json(dest,note)
            if (i+1)%50==0 or i+1==len(rows):
                note={'completed':i+1,'expected':len(rows),'seconds':time.monotonic()-started,'method':a.method,'split':a.split}
                save_json(out/f'progress_{a.shard}.json',note);print(json.dumps(note),flush=True)
    if any(p.requires_grad or p._version!=versions[n] for n,p in model.named_parameters()):raise RuntimeError('Inference modified model')
    trace.close();save_json(out/f'complete_{a.shard}.json',{'status':'complete','records':len(rows),'protocol_sha256':identity,'shards':a.shards})

if __name__=='__main__':main()
