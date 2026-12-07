"""Full-validation routing interventions; calibration uses frozen training IDs only."""
import argparse
import fcntl
import json
import time
from pathlib import Path
import lpips
import torch
import numpy as np
from PIL import Image
from .model import ROOT,CODE,build,read_rows,save_json,sha
from .adapters import load_adapter
from .trace import SingleStepTrace
from .native_worker import picture,rgb_tensor,asset_box
from .interventions import Interventions,LAYERS,norm_match


def load(engineering=False):
    cfg=json.loads((CODE/'configs/rank.json').read_text())
    checkpoint=ROOT/'audit/check.pt' if engineering else ROOT/'training/rank/final.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if not engineering and (not state['complete'] or state['step']!=3208 or state['identity']['engineering']):
        raise RuntimeError('Complete formal rank checkpoint required')
    model,_=build(cfg);load_adapter(model,state['adapter']);model.eval().requires_grad_(False)
    return model,checkpoint


def input_tensor(row):return rgb_tensor(picture(row,'input'))[None].cuda().to(torch.bfloat16).unsqueeze(2)


def predict(model,trace,x):
    trace.reset()
    with torch.autocast('cuda',dtype=torch.bfloat16):value=model(x).squeeze(2)
    event=trace.result()
    return value,event


def calibration(model,checkpoint,engineering=False):
    all_rows={r['pair_id']:r for r in read_rows(ROOT/'data/train.jsonl')}
    entries=list(map(json.loads,(ROOT/'data/ledger_uniform_02.jsonl').read_text().splitlines()))[:16]
    rows=[all_rows[e['pair_id']] for e in entries]
    capture=Interventions(model);trace=SingleStepTrace(model);norms={i:[] for i in LAYERS}
    with torch.inference_mode():
        for row in rows:
            capture.reset();predict(model,trace,input_tensor(row))
            for index in LAYERS:norms[index].append(capture.direction_norms[index].reshape(-1))
    capture.close();trace.close()
    thresholds={};stats={}
    for index,values in norms.items():
        values=torch.cat(values);positive=values[values>0]
        if not positive.numel():raise RuntimeError('No nonzero unmodulated directions in calibration')
        median=float(positive.median());thresholds[str(index)]=max(1e-12,1e-6*median)
        stats[str(index)]={'tokens':values.numel(),'median_positive_norm':median,'minimum_norm':float(values.min())}
    result={'status':'passed','engineering_only':engineering,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
        'rule':'max(1e-12, 1e-6 * median positive measured c=1 increment norm over fixed first16 training ledger records)',
        'sample_ids':[r['pair_id'] for r in rows],'split':'train','thresholds':thresholds,'norms':stats,
        'source_sha256':{n:sha(CODE/n) for n in ('interventions.py','diagnostics.py')},
        'matching_target':'Actual BF16 block output minus same-input block output with this adapter removed',
        'matching_direction':'Measured native BF16 c=1 branch increment retaining local s; equals s*g*Bz in real arithmetic',
        'selection_uses_validation_or_gt':False}
    dest=ROOT/'audit'/('intervention_calibration_engineering.json' if engineering else 'intervention_calibration.json')
    if dest.exists() and json.loads(dest.read_text())!=result:raise RuntimeError('Refuse to replace frozen calibration')
    save_json(dest,result)
    print('INTERVENTION_CALIBRATED',flush=True)
    return result


def engineering_check(model,checkpoint):
    cal=calibration(model,checkpoint,True)
    row=read_rows(ROOT/'data/train.jsonl')[0];x=input_tensor(row);trace=SingleStepTrace(model)
    results=[];versions={name:p._version for name,p in model.named_parameters()}
    with torch.inference_mode():
        baseline,_=predict(model,trace,x)
        capture=Interventions(model)
        observed,_=predict(model,trace,x)
        if not torch.equal(baseline,observed):raise RuntimeError('Observation hooks changed the native output')
        capture.close()
        for mode in ('uniform','global','shift','matched_norm'):
            capture=Interventions(model,mode,thresholds=cal['thresholds'])
            output,event=predict(model,trace,x)
            if not torch.isfinite(output).all():raise RuntimeError('Nonfinite intervention output')
            results.append({'mode':mode,'event':event,'max_output_change':float((output-baseline).abs().max()),
                            'layers':capture.results})
            if mode=='uniform':uniform_output=output.clone()
            capture.close()
        capture=Interventions(model,'matched_norm',thresholds=cal['thresholds'],null_relative=True)
        null_output,_=predict(model,trace,x)
        if not torch.equal(null_output,uniform_output):
            raise RuntimeError('Norm matching changed the uniform-routing null control')
        capture.close()
        # Independent FP32 geometric witness, including a zero-direction position.
        base=torch.zeros(1,1,1,2,3,device='cuda')
        actual=torch.tensor([[[[[0.,3.,4.],[2.,0.,0.]]]]],device='cuda')
        direction=torch.tensor([[[[[1.,0.,0.],[0.,0.,0.]]]]],device='cuda')
        result,stats=norm_match(base,actual,direction,1e-12,iterations=20)
        torch.testing.assert_close(result[0,0,0,0],torch.tensor([5.,0.,0.],device='cuda'),atol=1e-5,rtol=0)
        torch.testing.assert_close(result[0,0,0,1],actual[0,0,0,1],atol=0,rtol=0)
    trace.close()
    if any(p._version!=versions[name] or p.requires_grad for name,p in model.named_parameters()):
        raise RuntimeError('Intervention updated model parameters')
    save_json(ROOT/'audit/intervention_preflight.json',{'status':'passed','engineering_only':True,
        'checkpoint_sha256':sha(checkpoint),'normal_hook_output_error':0,'uniform_null_control_error':0,
        'results':results,'independent_vector_witness':stats,
        'source_sha256':{n:sha(CODE/n) for n in ('interventions.py','diagnostics.py')},
        'scope':'Real-model hooks and numeric construction; no trained quality claim'})
    print('INTERVENTION_PREFLIGHT_PASSED',flush=True)


def evaluate(model,checkpoint,args):
    cal=json.loads((ROOT/'audit/intervention_calibration.json').read_text())
    if cal['checkpoint_sha256']!=sha(checkpoint):raise RuntimeError('Calibration checkpoint mismatch')
    if any(sha(CODE/n)!=v for n,v in cal['source_sha256'].items()):raise RuntimeError('Calibration source changed')
    layer_set=LAYERS if args.layer=='all' else (int(args.layer),)
    name=args.mode if args.mode=='normal' else f'{args.mode}_{args.layer}'
    rows=read_rows(ROOT/'data/val.jsonl');selected=rows[args.shard::args.shards]
    fixed={sorted(r['pair_id'] for r in rows if r['scene']==scene)[i] for scene in {r['scene'] for r in rows} for i in (0,1)}
    out=ROOT/'interventions'/name;out.mkdir(parents=True,exist_ok=True)
    lock=(out/f'shard_{args.shard}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity={'mode':args.mode,'layers':list(layer_set),'checkpoint_sha256':sha(checkpoint),
              'calibration_sha256':sha(ROOT/'audit/intervention_calibration.json'),
              'validation_sha256':sha(ROOT/'data/val.jsonl'),'native_metric':'float LPIPS-VGG v0.1',
              'source_sha256':{n:sha(CODE/n) for n in ('diagnostics.py','interventions.py','native_worker.py')}}
    token=__import__('hashlib').sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    save_json(out/f'identity_{args.shard}.json',identity)
    trace=SingleStepTrace(model);capture=Interventions(model,args.mode,layer_set,cal['thresholds'])
    metric=lpips.LPIPS(net='vgg',version='0.1').cuda().eval().requires_grad_(False)
    versions={n:p._version for n,p in model.named_parameters()};started=time.monotonic()
    with torch.inference_mode():
        for i,row in enumerate(selected):
            dest=out/'records'/f"{row['pair_id']}.json"
            if dest.exists():
                note=json.loads(dest.read_text())
                if note['identity']!=token:raise RuntimeError('Intervention resume identity changed')
            else:
                capture.reset();prediction,event=predict(model,trace,input_tensor(row))
                pred=prediction.float().clamp(-1,1);gt=rgb_tensor(picture(row,'gt'))[None].cuda()
                mask=picture(row,'mask');roi=asset_box(mask);asset=None
                if roi is not None:
                    x0,y0,x1,y1=roi;asset=float(metric(pred[:,:,y0:y1,x0:x1],gt[:,:,y0:y1,x0:x1]).mean())
                note={'pair_id':row['pair_id'],'scene':row['scene'],'log_token':row['log_token'],'exposure_key':row['exposure_key'],
                    'identity':token,'lpips':float(metric(pred,gt).mean()),'asset_lpips':asset,'roi':roi,'event':event,'layers':capture.results}
                mask_array=torch.from_numpy((np.asarray(mask.convert('L'))>0).copy()).float()[None,None]
                for index,maps in capture.maps.items():
                    h,w=maps['relative'].shape[2:4]
                    asset_tokens=torch.nn.functional.adaptive_max_pool2d(mask_array,(h,w))[0,0].bool()
                    region={}
                    for region_name,selection in (('asset_intersecting_tokens',asset_tokens),('outside_asset_tokens',~asset_tokens)):
                        values=maps['relative'][0,0][selection]
                        strength=maps['strength'][0,0,:,:,0][selection]
                        region[region_name]={'n':int(selection.sum()),'relative_mean':values.mean(0).tolist() if values.numel() else None,
                                             'strength_mean':float(strength.mean()) if strength.numel() else None}
                    note['layers'][index]['regions']=region
                if row['pair_id'] in fixed:
                    png=out/'visuals'/f"{row['pair_id']}.png";png.parent.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(pred[0].add(1).mul(127.5).round().byte().permute(1,2,0).cpu().numpy()).save(png)
                    np.savez_compressed(png.with_suffix('.npz'),**{f'{layer}_{k}':v.numpy() for layer,m in capture.maps.items() for k,v in m.items()})
                    note['visual']={'path':str(png),'sha256':sha(png)}
                save_json(dest,note)
            if (i+1)%50==0 or i+1==len(selected):
                progress={'mode':name,'shard':args.shard,'completed':i+1,'expected':len(selected),'seconds':time.monotonic()-started}
                save_json(out/f'progress_{args.shard}.json',progress);print('INTERVENTION_PROGRESS',progress,flush=True)
    if any(p.requires_grad or p._version!=versions[n] for n,p in model.named_parameters()):raise RuntimeError('Diagnostic changed weights')
    capture.close();trace.close()
    save_json(out/f'complete_{args.shard}.json',{'status':'complete','identity':token,'records':len(selected),'shard':args.shard,'shards':args.shards})


def main():
    p=argparse.ArgumentParser();p.add_argument('--action',choices=['check','calibrate','evaluate'],required=True)
    p.add_argument('--mode',choices=['normal','uniform','global','shift','matched_norm'],default='normal')
    p.add_argument('--layer',choices=['all','4','9','14','19'],default='all')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);args=p.parse_args()
    if not 0<=args.shard<args.shards:raise ValueError('Invalid diagnostic shard')
    torch.set_num_threads(2);model,checkpoint=load(args.action=='check')
    if args.action=='check':engineering_check(model,checkpoint)
    elif args.action=='calibrate':calibration(model,checkpoint)
    else:evaluate(model,checkpoint,args)


if __name__=='__main__':main()
