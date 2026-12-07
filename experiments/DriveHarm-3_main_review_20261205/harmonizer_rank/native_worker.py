"""Native floating-output LPIPS with frozen original members and resumable shards."""
import argparse
import fcntl
import hashlib
import json
import time
from io import BytesIO
from pathlib import Path
import lpips
import numpy as np
import torch
from PIL import Image
from .adapters import load_adapter
from .model import ROOT,CODE,build,read_rows,save_json,sha
from .trace import SingleStepTrace


def picture(row,role):
    data=Path(row[role]).read_bytes()
    if hashlib.sha256(data).hexdigest()!=row['files'][role]['sha256']:
        raise ValueError('Native source image changed: '+row[role])
    with Image.open(BytesIO(data)) as image:return image.copy()


def rgb_tensor(p):
    rgb=p.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(rgb,dtype=np.float32).copy()).permute(2,0,1)/127.5-1


def asset_box(mask):
    # Byte-for-byte arithmetic of the original native evaluation crop, not the shared ROI.
    m=np.asarray(mask.convert('L').resize((1024,576),Image.Resampling.NEAREST))>0
    yy,xx=np.where(m)
    if not len(xx):return None
    cx,cy=(xx.min()+xx.max()+1)/2,(yy.min()+yy.max()+1)/2
    width,height=min(max(int(xx.max()-xx.min()+33),64),1024),min(max(int(yy.max()-yy.min()+33),64),576)
    x0,y0=max(0,min(1024-width,int(cx-width/2))),max(0,min(576-height,int(cy-height/2)))
    return [x0,y0,x0+width,y0+height]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=['A0','U','static','strength','rank'],required=True)
    parser.add_argument('--split',choices=['val','test','engineering'],required=True)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if not 0<=args.shard<args.shards:raise ValueError('Invalid shard')
    if args.limit and args.split!='engineering':raise ValueError('Partial evaluation is engineering only')
    mode=args.method if args.method in ('static','strength','rank') else 'static'
    cfg=json.loads((CODE/f'configs/{mode}.json').read_text())
    original_split='train' if args.split=='engineering' else args.split
    manifest=ROOT/f'data/{original_split}.jsonl'
    all_rows=read_rows(manifest)
    if args.limit:all_rows=all_rows[:args.limit]
    rows=all_rows[args.shard::args.shards]
    weight=None if args.method=='A0' else Path(cfg['initial_adapter']) if args.method=='U' else ROOT/f'training/{mode}/final.pt'
    contract={'method':args.method,'split':args.split,'manifest_sha256':sha(manifest),'records':len(all_rows),
        'base_sha256':cfg['checkpoint_sha256'],'adapter_sha256':None if weight is None else sha(weight),
        'size_wh':[1024,576],'precision':'original global BF16 autocast; LPIPS FP32',
        'metric':'LPIPS 0.1.4 VGG v0.1, float prediction clamped to [-1,1], no loss truncation',
        'aggregation':'variant mean per exposure, exposure mean per scene, equal scene mean',
        'prediction_png':'round((clamp(pred.float(),-1,1)+1)*127.5); metric uses float tensor before quantization',
        'source_sha256':{name:sha(CODE/name) for name in ('native_worker.py','model.py','adapters.py','trace.py','vendor/pix2pix_turbo_harmonizer.py')},
        'engineering_only':args.split=='engineering'}
    out=ROOT/'native_1024'/args.split/args.method
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/f'shard{args.shard}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=out/'protocol.json'
    shared_lock=(out/'protocol.lock').open('w');fcntl.flock(shared_lock,fcntl.LOCK_EX)
    if protocol.exists():
        if json.loads(protocol.read_text())!=contract:raise RuntimeError('Native evaluation identity changed')
    else:save_json(protocol,contract)
    fcntl.flock(shared_lock,fcntl.LOCK_UN)
    ph=sha(protocol)
    torch.set_num_threads(2)
    model,modules=build(cfg,with_adapter=args.method!='A0')
    if weight is not None:
        checkpoint=torch.load(weight,map_location='cpu',weights_only=False)
        if args.method not in ('U','A0'):
            if not checkpoint['complete'] or checkpoint['step']!=3208 or checkpoint['identity']['engineering']:
                raise RuntimeError('Formal final checkpoint required')
            if checkpoint['identity']['routing_mode']!=mode:raise RuntimeError('Checkpoint mode mismatch')
        load_adapter(model,checkpoint['adapter'])
    model.eval().requires_grad_(False)
    trace=SingleStepTrace(model)
    versions={name:p._version for name,p in model.named_parameters()}
    metric=lpips.LPIPS(net='vgg',version='0.1').cuda().eval().requires_grad_(False)
    calibration=Path(lpips.__file__).parent/'weights/v0.1/vgg.pth'
    if sha(calibration)!='a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868':
        raise RuntimeError('LPIPS calibration identity changed')
    started=time.monotonic();receipts=[]
    with torch.inference_mode():
        for row in rows:
            dest=out/'records'/f"{row['pair_id']}.json"
            png=out/'predictions'/f"{row['pair_id']}.png"
            if dest.exists():
                note=json.loads(dest.read_text())
                if note['protocol_sha256']!=ph or note['prediction_sha256']!=sha(png):
                    raise RuntimeError('Native resume identity mismatch')
            else:
                source=rgb_tensor(picture(row,'input'))[None].cuda()
                gt=rgb_tensor(picture(row,'gt'))[None].cuda()
                roi=asset_box(picture(row,'mask'))
                trace.reset();tick=time.monotonic()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    prediction=model(source.to(torch.bfloat16).unsqueeze(2)).squeeze(2)
                torch.cuda.synchronize()
                elapsed=time.monotonic()-tick
                event=trace.result()
                if prediction.shape!=(1,3,576,1024) or not torch.isfinite(prediction).all():
                    raise RuntimeError('Native prediction shape/finite check failed')
                pred=prediction.float().clamp(-1,1)
                score=float(metric(pred,gt).mean());input_score=float(metric(source,gt).mean())
                roi_score=None
                if roi is not None:
                    x0,y0,x1,y1=roi
                    roi_score=float(metric(pred[:,:,y0:y1,x0:x1],gt[:,:,y0:y1,x0:x1]).mean())
                pixels=pred[0].add(1).mul(127.5).round().byte().permute(1,2,0).cpu().numpy()
                png.parent.mkdir(parents=True,exist_ok=True)
                temp=png.with_suffix('.part');Image.fromarray(pixels).save(temp,format='PNG');temp.replace(png)
                note={'pair_id':row['pair_id'],'scene':row['scene'],'log_token':row['log_token'],
                    'camera':row['camera'],'exposure_key':row['exposure_key'],'sample_data_token':row['sample_data_token'],
                    'lpips':score,'input_lpips':input_score,'asset_lpips':roi_score,'roi':roi,
                    'protocol_sha256':ph,'prediction':str(png),'prediction_sha256':sha(png),
                    'input_sha256':row['files']['input']['sha256'],'gt_sha256':row['files']['gt']['sha256'],
                    'event':event,'seconds':elapsed}
                save_json(dest,note)
            receipts.append(note)
            if len(receipts)%50==0 or len(receipts)==len(rows):
                progress={'method':args.method,'split':args.split,'shard':args.shard,'completed':len(receipts),'expected':len(rows),
                          'seconds':time.monotonic()-started}
                save_json(out/f'progress_{args.shard}.json',progress);print('NATIVE_PROGRESS',progress,flush=True)
    if any(p.requires_grad or p._version!=versions[name] for name,p in model.named_parameters()):
        raise RuntimeError('Inference changed model parameters')
    trace.close()
    save_json(out/f'complete_{args.shard}.json',{'status':'complete','records':len(receipts),'protocol_sha256':ph,
        'ids_sha256':hashlib.sha256('\n'.join(r['pair_id'] for r in receipts).encode()).hexdigest(),
        'shard':args.shard,'shards':args.shards,'parameters_unchanged':True})


if __name__=='__main__':main()
