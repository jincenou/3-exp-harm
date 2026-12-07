"""Eight-GPU adapter-only DDP, resumable deterministic matched-budget pilot."""
import argparse
import json
import os
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
import lpips
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from common import ROOT,build,save_json,sha,frozen_hash
from data import Pairs
from experts import adapter_state,load_adapter
from checkpoints import ensure_final

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',required=True,choices=['B1','B2','B3'])
    parser.add_argument('--trial',dest='run',required=True)
    parser.add_argument('--steps',type=int)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--engineering',action='store_true')
    args=parser.parse_args()
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    cfg=json.loads((ROOT/'config.json').read_text())
    assert world==cfg['world_size'] or (args.engineering and world in (1,2,4,8)), 'Worker count differs from locked configuration'
    accumulation=8//world
    torch.cuda.set_device(local);torch.set_num_threads(4)
    dist.init_process_group('nccl',timeout=timedelta(minutes=20))
    steps=args.steps or cfg['train_steps']
    if not args.engineering:
        assert args.run==args.method and steps==cfg['train_steps']
    out=ROOT/'runs'/args.run;out.mkdir(parents=True,exist_ok=True)
    model,experts=build(args.method)
    init=torch.load(ROOT/'checkpoints/init.pt',map_location='cpu',weights_only=True)
    init={n:v for n,v in init.items() if args.method!='B1' or '.router.' not in n}
    load_adapter(model,init)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],betas=cfg['betas'],weight_decay=cfg['weight_decay'])
    frozen_before=frozen_hash(model) if rank==0 else None
    net=DDP(model,device_ids=[local],broadcast_buffers=False,find_unused_parameters=False)
    train=Pairs(ROOT/'audit/train.jsonl')
    sampler=DistributedSampler(train,num_replicas=world,rank=rank,shuffle=True,seed=cfg['seed'],drop_last=True)
    loader=DataLoader(train,batch_size=1,sampler=sampler,num_workers=2,pin_memory=True,persistent_workers=True)
    metric=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    step=0
    if args.resume:
        checkpoint=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        assert checkpoint['config_sha256']==sha(ROOT/'config.json') and checkpoint['train_sha256']==sha(ROOT/'audit/train.jsonl')
        assert checkpoint['method']==args.method and checkpoint['world_size']==world
        load_adapter(model,checkpoint['adapter']);optimizer.load_state_dict(checkpoint['optimizer']);step=checkpoint['step']
    elif (out/'latest.pt').exists():
        raise FileExistsError('Use --resume for an existing training run')
    updates_per_epoch=len(loader)//accumulation
    epoch=step//updates_per_epoch;offset=(step%updates_per_epoch)*accumulation
    calls=[0]
    def count(*unused):calls[0]+=1
    handle=model.unet.dit.register_forward_hook(count)
    if rank==0:
        save_json(out/'effective.json',dict(cfg,method=args.method,steps=steps,world_size=world,
            train_pairs=len(train),actual_accumulation=accumulation,engineering_only=args.engineering,
            equivalent_epochs=steps*8/len(train),train_sha256=sha(ROOT/'audit/train.jsonl'),
            config_sha256=sha(ROOT/'config.json'),initial_sha256=sha(ROOT/'checkpoints/init.pt'),
            frozen_sha256=frozen_before,trainable_count=sum(p.numel() for p in params),optimizer_names=list(adapter_state(model))))
    while step<steps:
        sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        accumulated=torch.zeros(3,device='cuda')
        for batch_i,batch in enumerate(loader):
            if batch_i<offset:continue
            if batch_i>=updates_per_epoch*accumulation:break
            if batch_i%accumulation==0:start=time.perf_counter()
            calls[0]=0
            x=batch['source'].cuda(non_blocking=True).to(torch.bfloat16);target=batch['target'].cuda(non_blocking=True)
            sync=(batch_i+1)%accumulation==0
            with nullcontext() if sync else net.no_sync():
                with torch.autocast('cuda',dtype=torch.bfloat16):y=net(x).squeeze(2)
                assert calls[0]==1
                mse=torch.nn.functional.mse_loss(y.float(),target.float())
                perceptual=metric(y.float(),target.float()).clamp(0,.3).mean()
                loss=mse+.3*perceptual
                assert torch.isfinite(loss)
                (loss/accumulation).backward()
            accumulated+=torch.stack((loss.detach(),mse.detach(),perceptual.detach()))/accumulation
            if not sync:continue
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step();optimizer.zero_grad(set_to_none=True);step+=1
            values=torch.cat((accumulated,torch.as_tensor(norm,device='cuda').reshape(1)))
            accumulated=torch.zeros(3,device='cuda')
            dist.all_reduce(values);values/=world
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            if step==1:
                save_json(out/f'rank{rank}.json',dict(rank=rank,gpu=str(torch.cuda.get_device_properties(local).uuid),
                    sample_id=batch['id'][0],source_shape=list(x.shape),target_shape=list(target.shape),optimizer_updated=True))
            if rank==0 and (step<=5 or step%10==0):
                event=dict(step=step,epoch=epoch,loss=values[0].item(),mse=values[1].item(),lpips=values[2].item(),
                    grad_norm=values[3].item(),seconds=elapsed,peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)
                with (out/'train.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
                save_json(out/'status.json',dict(status='training',method=args.method,world_size=world,**event))
                print(json.dumps(event),flush=True)
            if step==10 or step%cfg['checkpoint_every']==0 or step==steps:
                if rank==0:
                    assert frozen_hash(model)==frozen_before
                    checkpoint=dict(adapter=adapter_state(model),optimizer=optimizer.state_dict(),step=step,method=args.method,
                        config_sha256=sha(ROOT/'config.json'),train_sha256=sha(ROOT/'audit/train.jsonl'),world_size=world)
                    torch.save(checkpoint,out/'latest.tmp');(out/'latest.tmp').replace(out/'latest.pt')
                    if step==steps:
                        torch.save(checkpoint,out/'final.tmp');(out/'final.tmp').replace(out/'final.pt')
                dist.barrier()
            if step%cfg['validation_every']==0 or step==steps:
                # Fixed scene-balanced diagnostic subset; no checkpoint selection.
                val=Pairs(ROOT/'audit/val.jsonl')
                chosen=[]
                for scene in sorted({r['scene'] for r in val.rows}):
                    indexes=[i for i,r in enumerate(val.rows) if r['scene']==scene]
                    chosen.extend(indexes[::max(1,len(indexes)//16)][:16])
                scores=[]
                with torch.no_grad():
                    for i in chosen[rank::world]:
                        row=val[i]
                        with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(row['source'][None].cuda().to(torch.bfloat16)).squeeze(2)
                        scores.append(dict(scene=row['scene'],lpips=float(metric(pred.float(),row['target'][None].cuda()).mean())))
                gathered=[None]*world;dist.all_gather_object(gathered,scores)
                if rank==0:
                    scores=sum(gathered,[])
                    per_scene={s:sum(r['lpips'] for r in scores if r['scene']==s)/sum(r['scene']==s for r in scores) for s in {r['scene'] for r in scores}}
                    with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,scene_lpips=per_scene,mean=sum(per_scene.values())/len(per_scene)))+'\n')
            if step>=steps:break
        epoch+=1;offset=0
    handle.remove()
    if rank==0:
        if not args.engineering:
            ensure_final(ROOT,args.method)
        save_json(out/'status.json',dict(status='complete',method=args.method,world_size=world,step=step,frozen_unchanged=True))
    dist.destroy_process_group()

if __name__=='__main__':main()
