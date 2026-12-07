"""Paired B1/B2 training; shared GT supervision and detached current-model rollout.

Engineering probes may use any declared initialization. Formal temporal runs
require a passed, experiment-specific launch gate and a common stage-one hash.
"""
import argparse
import sys
import resource
from contextlib import nullcontext
from datetime import timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import lpips
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

OLD=Path('/mnt/ojc/workplace2/dh_history_rollout/b_experiment')
RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(OLD/'code'))

from b_model import ROOT, Samples, build, load_rows, save_json, self_history, sha
from opticalflow_loss import TorchvisionRAFT, CharbonnierLoss, get_temporal_loss
from broadcast_storage import BroadcastPreservingSaveOnCPU

def tensor_digest(model,trainable=None):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        if trainable is not None and p.requires_grad!=trainable:continue
        digest.update(name.encode());digest.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()

def cpu_state(module):
    return {k:v.detach().cpu() if isinstance(v,torch.Tensor) else v for k,v in module.state_dict().items()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--ledger',required=True)
    parser.add_argument('--branch',choices=['S1','B1','B2'],required=True)
    parser.add_argument('--run',required=True)
    parser.add_argument('--initial')
    parser.add_argument('--engineering',action='store_true')
    parser.add_argument('--max-updates',type=int)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if not args.engineering or args.max_updates != 2:
        raise RuntimeError('This entry is limited to exactly two engineering updates; no formal training')
    cfg=json.loads(Path(args.config).read_text())
    if cfg.get('decode_current_only') or cfg.get('vae_recompute'):
        raise ValueError('Low-memory VAE modifications are excluded; use the full upstream VAE path')
    rank,local,world=[int(os.environ.get(k,d)) for k,d in [('RANK',0),('LOCAL_RANK',0),('WORLD_SIZE',1)]]
    torch.cuda.set_device(local);torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(cfg['allocator_cap_gib']*2**30/torch.cuda.get_device_properties(local).total_memory,local)
    reservation=torch.empty(cfg['allocator_reserve_gib']*2**30,dtype=torch.uint8,device=f'cuda:{local}');del reservation
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=30))
    single=args.branch=='S1'
    storage_manager=BroadcastPreservingSaveOnCPU()
    if not args.engineering:
        gate=json.loads((ROOT/'configs/launch_gate.json').read_text())
        if not gate.get('single_stage_approved'):raise RuntimeError('Common single-stage launch gate not passed')
        if not single:
            if not gate.get('temporal_approved'):raise RuntimeError('Long-validation temporal launch gate not passed')
            if not args.initial or sha(args.initial)!=gate['common_single_checkpoint_sha256']:raise RuntimeError('Wrong shared single-frame checkpoint')
    if single and args.initial:raise ValueError('Strict S1 starts only from foundation weights')
    out=Path(args.run).resolve()
    if not out.is_relative_to(RUN/'probes'):raise ValueError('Probe output must be below this isolated run')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/f'rank{rank}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    entries=load_rows(args.ledger)
    meta=json.loads(Path(args.ledger).with_suffix('.meta.json').read_text())
    if sha(args.ledger)!=meta['ledger_sha256'] or sha(args.manifest)!=meta['manifest_sha256']:raise ValueError('Manifest/ledger hash mismatch')
    effective=meta['effective_batch']
    if effective%world:raise ValueError('World size must divide effective batch')
    for i,e in enumerate(entries):
        if (e['update'],e['slot'])!=divmod(i,effective):raise ValueError('Noncontiguous ledger')
        if single and e['history_present']:raise ValueError('S1 ledger contains history')
    maximum=meta['updates'] if args.max_updates is None else min(args.max_updates,meta['updates'])
    if maximum<1:raise ValueError('At least one optimizer update is required')
    if (out/'latest.pt').exists() and not args.resume:raise FileExistsError('Run exists; resume explicitly')
    began=time.monotonic()
    model,initial_audit=build(cfg,args.initial,device=f'cuda:{local}')
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=cfg['learning_rate'],betas=cfg['betas'],
        eps=cfg['eps'],weight_decay=cfg['weight_decay'],foreach=False)
    metric=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    raft=None if single else TorchvisionRAFT(device=f'cuda:{local}',use_small=False)
    if raft:raft.model.requires_grad_(False).to(dtype=torch.bfloat16)
    temp_loss=CharbonnierLoss(eps=1e-3)
    identity={'config_sha256':sha(args.config),'manifest_sha256':sha(args.manifest),'ledger_sha256':sha(args.ledger),
        'branch':args.branch,'initial_sha256':sha(args.initial) if args.initial else None,'engineering':args.engineering,
        'code_sha256':{p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('broadcast_storage.py'),OLD/'code/b_model.py',OLD/'code/vae_memory.py']}}
    step=0;history_calls=0
    if args.resume:
        state=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        if state['identity']!=identity:raise ValueError('Resume identity mismatch')
        model.unet.load_state_dict(state['state_dict_unet'],strict=True)
        model._inner_vae().load_state_dict(state['state_dict_vae'],strict=True)
        optimizer.load_state_dict(state['optimizer']);step=state['step'];history_calls=state['history_calls_per_rank']
        del state
    if step>=maximum:raise ValueError('Checkpoint already reaches requested update limit')
    frozen_before=tensor_digest(model,False)
    if rank==0:
        save_json(out/'initialization.json',initial_audit)
        save_json(out/'effective.json',dict(identity,config=cfg,world_size=world,effective_batch=effective,
            accumulation=effective//world,requested_updates=maximum,optimizer_reset=not args.resume,
            rank=rank,initialization_seconds=time.monotonic()-began,precision='BF16 autocast; declared parameter and AdamW state dtype',
            source_config=str(Path(args.config).resolve()),source_manifest=str(Path(args.manifest).resolve()),source_ledger=str(Path(args.ledger).resolve())))
    wrapped=DistributedDataParallel(model,device_ids=[local],broadcast_buffers=False,find_unused_parameters=True,
        gradient_as_bucket_view=True) if world>1 else model
    local_entries=[e for e in entries[step*effective:maximum*effective] if e['slot']%world==rank]
    dataset=Samples(args.manifest,local_entries,single=single,size=tuple(cfg['size']))
    loader=DataLoader(dataset,batch_size=None,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    iterator=iter(loader)
    stop=[False]
    def request_stop(*unused):stop[0]=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    frozen_params=[(n,p) for n,p in model.named_parameters() if not p.requires_grad]
    totals=[]
    def synchronize_digest():
        digest=tensor_digest(model)
        if world>1:
            all_digests=[None]*world;dist.all_gather_object(all_digests,digest)
            if len(set(all_digests))!=1:raise RuntimeError('Ranks disagree on full model parameter digest')
        return digest
    def checkpoint(current_step,complete=False):
        if world>1:dist.barrier()
        if rank==0:
            data={'state_dict_unet':cpu_state(model.unet),'state_dict_vae':cpu_state(model._inner_vae()),
                'optimizer':optimizer.state_dict(),'step':current_step,'identity':identity,
                'history_calls_per_rank':history_calls,'supervised_samples':current_step*effective,'complete':complete}
            temporary=out/'latest.tmp';torch.save(data,temporary);temporary.replace(out/'latest.pt')
            if current_step in cfg['weight_checkpoints'] or complete:
                weights={k:v for k,v in data.items() if k!='optimizer'}
                path=out/f'model_{current_step:06}.pkl';tmp=path.with_suffix('.tmp');torch.save(weights,tmp);tmp.replace(path)
                save_json(path.with_suffix('.json'),{'sha256':sha(path),'step':current_step,'identity':identity,'complete':complete})
            del data
        if world>1:dist.barrier()
    start_digest=synchronize_digest()
    for update in range(step,maximum):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
        stats=torch.zeros(6,device=f'cuda:{local}',dtype=torch.float64)
        for micro in range(effective//world):
            batch=next(iterator);entry=batch['entry']
            assert int(entry['update'])==update
            present=bool(entry['history_present']);x=batch['inputs'];g=batch['gt']
            # Generate all eight outputs even if this supervised example drops history.
            # A later skip optimization requires a separate equivalence check.
            own=self_history(model,x,int(entry['rng_seed']),tuple(cfg['size'])) if args.branch=='B2' else None
            if own is not None:history_calls+=8
            source=x[-1,:,None]
            target=g[-1,:,None]
            if present:
                refs=own if args.branch=='B2' else g[-5:-1].flip(0).permute(1,0,2,3)
                source=torch.cat([source,refs],dim=1)
                target=torch.cat([target,g[-5:-1].flip(0).permute(1,0,2,3)],dim=1)
            source=source[None].cuda().to(torch.bfloat16);target=target[None].cuda()
            sync=nullcontext() if world==1 or micro==effective//world-1 else wrapped.no_sync()
            with sync:
                torch.manual_seed(int(entry['rng_seed']))
                storage=storage_manager.context() if cfg['saved_tensor_storage']=='broadcast_cpu' else nullcontext()
                with storage:
                    with torch.autocast('cuda',dtype=torch.bfloat16):prediction=wrapped(source)
                    l2=F.mse_loss(prediction[:,:,:1].float(),target[:,:,:1].float())
                    lp=metric(prediction[:,:,0].float(),target[:,:,0].float()).mean()
                    temporal=prediction.new_tensor(0.).float()
                    if present:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            temporal=get_temporal_loss(prediction.float(),target.float(),raft,temp_loss)
                    loss=l2+cfg['lambda_lpips']*lp.clamp(0,.3)+cfg['lambda_temporal']*temporal
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite supervised loss')
                (loss/(effective//world)).backward()
            stats+=torch.stack([loss.detach().double(),l2.detach().double(),lp.detach().double(),temporal.detach().double(),(lp.detach()>.3).double(),loss.detach().new_tensor(float(present)).double()])
            del source,target,prediction,loss,l2,lp,temporal,batch,own,x,g
        norm=torch.nn.utils.clip_grad_norm_(parameters,cfg['max_grad_norm'],error_if_nonfinite=True)
        if update==step:
            grads={'dit':[n for n,p in model.unet.named_parameters() if p.grad is not None],
                   'vae':[n for n,p in model._inner_vae().named_parameters() if p.grad is not None]}
            if not grads['dit'] or not grads['vae']:raise RuntimeError('Missing DiT or VAE gradients')
            if any(p.grad is not None for _,p in frozen_params):raise RuntimeError('Frozen parameter has gradients')
            save_json(out/f'gradients_rank{rank}.json',grads)
        gradient_digest=hashlib.sha256()
        for name,parameter in model.named_parameters():
            gradient_digest.update(name.encode())
            gradient_digest.update(b'None' if parameter.grad is None else parameter.grad.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        gradient_hash=gradient_digest.hexdigest()
        gradient_hashes=[gradient_hash]
        if world>1:
            gradient_hashes=[None]*world;dist.all_gather_object(gradient_hashes,gradient_hash)
        if len(set(gradient_hashes))!=1:raise RuntimeError('Ranks disagree on accumulated and clipped gradients')
        optimizer.step()
        state_digest=hashlib.sha256()
        for name,parameter in model.named_parameters():
            for key,value in optimizer.state.get(parameter,{}).items():
                state_digest.update((name+'/'+key).encode())
                state_digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if torch.is_tensor(value) else repr(value).encode())
        optimizer_hash=state_digest.hexdigest();optimizer_hashes=[optimizer_hash]
        if world>1:
            optimizer_hashes=[None]*world;dist.all_gather_object(optimizer_hashes,optimizer_hash)
        if len(set(optimizer_hashes))!=1:raise RuntimeError('Ranks disagree on AdamW state')
        save_json(out/f'rank{rank}_update{update+1}_identity.json',{'gradient_hashes':gradient_hashes,'optimizer_hashes':optimizer_hashes,'rank':rank,'max_host_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
        save_json(out/f'rank{rank}_storage_summary.json',storage_manager.report())
        if world>1:dist.all_reduce(stats)
        stats/=effective
        torch.cuda.synchronize();seconds=time.monotonic()-started
        peak=torch.tensor(torch.cuda.max_memory_allocated(),device=f'cuda:{local}',dtype=torch.int64)
        if world>1:dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        stop_tensor=torch.tensor(int(stop[0]),device=f'cuda:{local}')
        if world>1:dist.all_reduce(stop_tensor,op=dist.ReduceOp.MAX)
        current=update+1
        if rank==0:
            record={'step':current,'total_updates':maximum,'loss':stats[0].item(),'mse':stats[1].item(),
                'lpips_unclamped':stats[2].item(),'temporal':stats[3].item(),'lpips_saturated_fraction':stats[4].item(),
                'history_fraction':stats[5].item(),'grad_norm':float(norm),'step_seconds':seconds,
                'peak_allocated_bytes':int(peak),'supervised_samples':current*effective,'history_forward_samples':history_calls*world,
                'elapsed_seconds':time.monotonic()-began,'status':'running'}
            with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
            save_json(out/'status.json',record);print(json.dumps(record),flush=True)
        if not args.engineering and (current%cfg['checkpoint_every']==0 or current==maximum or stop_tensor.item()):
            checkpoint(current,complete=current==maximum)
        if stop_tensor.item():break
    final_digest=synchronize_digest()
    if tensor_digest(model,False)!=frozen_before:raise RuntimeError('Frozen parameters changed')
    if final_digest==start_digest:raise RuntimeError('No model parameters changed')
    if rank==0:
        save_json(out/'completion.json',{'status':'completed' if current==maximum else 'stopped_after_checkpoint',
            'engineering':args.engineering,'formal_training':False,'saved_tensor_storage':cfg['saved_tensor_storage'],'step':current,'requested_updates':maximum,'full_parameter_digest':final_digest,
            'initial_parameter_digest':start_digest,'frozen_parameter_digest':frozen_before,
            'rank_parameters_identical':True,'supervised_samples':current*effective,'elapsed_seconds':time.monotonic()-began})
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
