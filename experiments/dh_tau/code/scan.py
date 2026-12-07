"""One independent model per worker; sequential tau mutation; atomic per-frame resume."""
import argparse
import json
import time
import torch
import lpips
from core import ROOT, GRID, build, set_tau, save_json, sha, digest, load_image, save_image, metrics, roi_metrics, single_identity, validate_source

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',required=True,choices=['val','test'])
    p.add_argument('--taus',type=int,nargs='+',default=GRID)
    p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1)
    p.add_argument('--limit',type=int)
    a=p.parse_args();assert set(a.taus)<=set(GRID)
    if not a.limit:
        assert json.loads((ROOT/'audit/smoke.json').read_text())['status']=='passed'
        if a.split=='test':
            selection=json.loads((ROOT/'audit/selection.json').read_text())
            assert selection  # Selection is created only after full validation coverage.
    torch.set_num_threads(4)
    records=list(map(json.loads,(ROOT/'audit'/f'{a.split}.jsonl').read_text().splitlines()))
    records=records[a.shard_index::a.shard_count]
    if a.limit:records=records[:a.limit]
    base=ROOT/'runs'/('single_smoke' if a.limit else 'single')/a.split
    identities={t:single_identity(a.split,t) for t in a.taus}
    identity_hash={t:digest(identities[t]) for t in a.taus}
    for t in a.taus:
        dest=base/f'tau_{t}';dest.mkdir(parents=True,exist_ok=True)
        identity_file=dest/'identity.json'
        if identity_file.exists():assert json.loads(identity_file.read_text())==identities[t],f'Stale identity: {dest}'
        else:save_json(identity_file,identities[t])
        (dest/'rows').mkdir(exist_ok=True);(dest/'images').mkdir(exist_ok=True)
    def completed(row,t):
        path=base/f'tau_{t}/rows'/f'{row["exposure_id"]}.json'
        if not path.exists():return False
        saved=json.loads(path.read_text());im=base/f'tau_{t}/images'/f'{row["exposure_id"]}.png'
        assert saved['identity_sha256']==identity_hash[t],f'Stale row {path}'
        assert im.exists() and sha(im)==saved['image_sha256'],f'Corrupt image {im}'
        return True
    todo=[(r,[t for t in a.taus if not completed(r,t)]) for r in records]
    todo=[(r,ts) for r,ts in todo if ts]
    if not todo:print('All records already validated',flush=True);return
    model=build(250);perceptual=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    count=[0]
    model.unet.dit.register_forward_hook(lambda *unused:count.__setitem__(0,count[0]+1))
    started=time.time()
    with torch.inference_mode():
        warm=load_image(todo[0][0]['paths']['input'])[None,:,None].cuda().to(torch.bfloat16)
        for _ in range(3):
            with torch.autocast('cuda',dtype=torch.bfloat16):model(warm)
        del warm
        for i,(r,taus) in enumerate(todo):
            validate_source(r)
            source_float=load_image(r['paths']['input'])[None].cuda()
            source=source_float[:,:,None].to(torch.bfloat16)
            gt=load_image(r['paths']['gt'])[None].cuda()
            input_scores=metrics(source_float,gt,perceptual)
            for t in taus:
                set_tau(model,t);count[0]=0
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(source).squeeze(2)
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                assert count[0]==1 and torch.isfinite(pred).all()
                peak=torch.cuda.max_memory_allocated()
                row=dict(id=r['exposure_id'],scene=r['scene'],camera=r['camera'],edited=r['edited'],tau=t,
                         protocol='single_history0',render_version='production_fd16d868f91f8388',
                         identity_sha256=identity_hash[t],seconds=elapsed,dit_calls=count[0],peak_gpu_bytes=peak,
                         **metrics(pred,gt,perceptual),**roi_metrics(pred,gt,perceptual,r['bbox']),
                         **{'input_'+k:v for k,v in input_scores.items()})
                dest=base/f'tau_{t}';im=dest/'images'/f'{r["exposure_id"]}.png'
                save_image(pred[0],im);row['image_sha256']=sha(im)
                save_json(dest/'rows'/f'{r["exposure_id"]}.json',row)
            if (i+1)%10==0 or i+1==len(todo):
                progress=dict(split=a.split,shard_index=a.shard_index,shard_count=a.shard_count,
                              done=i+1,total=len(todo),taus=a.taus,seconds=time.time()-started,gpu=str(torch.cuda.get_device_properties(0).uuid))
                save_json(base/f'progress_{a.shard_index}_{a.shard_count}.json',progress);print(json.dumps(progress),flush=True)
    save_json(base/f'completed_{a.shard_index}_{a.shard_count}.json',dict(status='complete',frames=len(records),identities=identity_hash))

if __name__=='__main__':main()
