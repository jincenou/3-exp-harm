"""Isolated full-compute capacity witnesses; never emits formal model weights.

CPU mode uses only saved-tensor host storage. All original model operations,
five-frame output and losses are retained. Resolution changes are separately
labelled candidates, not claimed equivalent to 1024 training.
"""
import argparse,contextlib,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path

OLD=Path('/mnt/ojc/workplace2/dh_history_rollout/b_experiment')
sys.path.insert(0,str(OLD/'code'))
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from b_model import build,rgb_tensor,self_history,sha,save_json
from opticalflow_loss import TorchvisionRAFT,CharbonnierLoss,get_temporal_loss
from broadcast_storage import BroadcastPreservingSaveOnCPU

def tensor_hash(t):
    t=t.detach().cpu().contiguous()
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

def model_hash(model,grad=False):
    out={}
    for n,p in model.named_parameters():
        t=p.grad if grad else p
        out[n]=None if t is None else tensor_hash(t)
    return out

def optimizer_hash(optimizer,named):
    return {n:{k:tensor_hash(v) if torch.is_tensor(v) else v for k,v in optimizer.state.get(p,{}).items()} for n,p in named}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--width',type=int,required=True);ap.add_argument('--branch',choices=['S1','B1','B2'],required=True)
    ap.add_argument('--storage',choices=['gpu','cpu'],required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((OLD/'configs/full_compute_candidate.json').read_text());cfg['size']=[args.width,args.width*9//16]
    torch.cuda.set_device(0);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(36 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    reservation=torch.empty(35 * 2**30,dtype=torch.uint8,device='cuda:0');del reservation
    start=time.monotonic();phase='initialization';records=[]
    compact_storage=BroadcastPreservingSaveOnCPU()
    contract={'engineering_only':True,'formal_training':False,'size_wh':cfg['size'],'branch':args.branch,'saved_tensor_storage':args.storage,
      'full_vae_decode':True,'additional_recomputation':False,'parameter_dtype':'FP32','autocast':'BF16','seed':cfg['seed'],
      'microbatch':1,'gradient_accumulation':2,'optimizer_updates_planned':2,'history_policy':'all supervised temporal probes use full four histories; S1 no history',
      'training_world_size':1,'capacity_only_not_formal_E32_or_DDP_validation':True,'cpu_storage_variant':'broadcast-preserving save_on_cpu','allocator_reserve_gib':35,'allocator_cap_gib':36,'reserved_memory_is_primed_not_minimum_requirement':True,
      'source_sha256':{str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('broadcast_storage.py'),OLD/'code/b_model.py',OLD/'configs/full_compute_candidate.json',OLD/'data/windows_W9.jsonl']},
      'torch_version':torch.__version__,'python':sys.version,'gpu':torch.cuda.get_device_name(),
      'cuda_total_bytes':torch.cuda.get_device_properties(0).total_memory,'cublas_tf32_override':os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')}
    save_json(out/'contract.json',contract)
    def status(state):
        torch.cuda.synchronize()
        save_json(out/'status.json',{'state':state,'phase':phase,'elapsed_seconds':time.monotonic()-start,
         'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),
         'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
         'max_host_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'completed_updates':len(records)})
        print(state,phase,round(time.monotonic()-start,2),flush=True)
    try:
        model,audit=build(cfg,device='cuda:0');save_json(out/'initialization.json',audit)
        named=list(model.named_parameters());params=[p for _,p in named if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],betas=cfg['betas'],eps=cfg['eps'],weight_decay=cfg['weight_decay'],foreach=False)
        metric=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
        raft=None if args.branch=='S1' else TorchvisionRAFT(device='cuda:0',use_small=False)
        if raft:raft.model.requires_grad_(False).to(dtype=torch.bfloat16)
        temp_loss=CharbonnierLoss(eps=1e-3)
        ledger=[json.loads(l) for l in (OLD/'data/ledger_temporal_seed20261203_steps2_E8_v2.jsonl').read_text().splitlines()]
        chosen=[x for x in ledger if x['history_present']][:4]
        assert len(chosen)==4
        windows=[json.loads(l) for l in (OLD/'data/windows_W9.jsonl').read_text().splitlines()]
        samples=[]
        for e in chosen:
            w=windows[e['index']]
            for frame in w['frames']:
                for role in ['input','gt']:assert sha(frame['paths'][role])==frame['file_sha256'][role]
            samples.append((e,w,torch.stack([rgb_tensor(f['paths']['input'],tuple(cfg['size'])) for f in w['frames']]),
                           torch.stack([rgb_tensor(f['paths']['gt'],tuple(cfg['size'])) for f in w['frames']])))
        save_json(out/'samples.json',[{'entry':e,'window_id':w['window_id'],'stage':w['stage']} for e,w,_,_ in samples])
        save_json(out/'initial_parameter_hashes.json',model_hash(model))
        for update in range(2):
            optimizer.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();step_start=time.monotonic();micro_records=[]
            for micro,(e,w,x,g) in enumerate(samples[update*2:update*2+2]):
                phase=f'update{update+1}.micro{micro+1}.rollout';status('running')
                own=self_history(model,x,int(e['rng_seed']),tuple(cfg['size'])) if args.branch=='B2' else None
                source=x[-1,:,None];target=g[-1,:,None]
                if args.branch!='S1':
                    refs=own if args.branch=='B2' else g[-5:-1].flip(0).permute(1,0,2,3)
                    source=torch.cat([source,refs],1);target=torch.cat([target,g[-5:-1].flip(0).permute(1,0,2,3)],1)
                source=source[None].cuda().to(torch.bfloat16);target=target[None].cuda();torch.manual_seed(int(e['rng_seed']))
                phase=f'update{update+1}.micro{micro+1}.forward';status('running')
                storage=compact_storage.context() if args.storage=='cpu' else contextlib.nullcontext()
                with storage:
                    with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(source)
                    assert prediction.shape==source.shape
                    phase=f'update{update+1}.micro{micro+1}.loss';status('running')
                    l2=F.mse_loss(prediction[:,:,:1].float(),target[:,:,:1].float())
                    lp=metric(prediction[:,:,0].float(),target[:,:,0].float()).mean()
                    temporal=prediction.new_tensor(0.).float()
                    if args.branch!='S1':
                        with torch.autocast('cuda',dtype=torch.bfloat16):temporal=get_temporal_loss(prediction.float(),target.float(),raft,temp_loss)
                    loss=l2+cfg['lambda_lpips']*lp.clamp(0,.3)+cfg['lambda_temporal']*temporal
                    scaled_loss=loss/2
                assert torch.isfinite(loss)
                evidence={'sample_id':w['window_id'],'output_shape':list(prediction.shape),'output_hash':tensor_hash(prediction),
                          'loss':float(loss.detach()),'mse':float(l2.detach()),'lpips':float(lp.detach()),'temporal':float(temporal.detach())}
                phase=f'update{update+1}.micro{micro+1}.backward';status('running');scaled_loss.backward();micro_records.append(evidence)
                del source,target,prediction,l2,lp,temporal,loss,scaled_loss,own
                save_json(out/'storage_summary.json',compact_storage.report())
            phase=f'update{update+1}.clip_and_update';status('running')
            norm=torch.nn.utils.clip_grad_norm_(params,cfg['max_grad_norm'],error_if_nonfinite=True)
            gradients=model_hash(model,grad=True)
            assert any(v is not None for k,v in gradients.items() if k.startswith('unet.'))
            assert any(v is not None for k,v in gradients.items() if k.startswith('trainable_vae.'))
            assert all(p.grad is None for n,p in named if not p.requires_grad)
            optimizer.step();torch.cuda.synchronize()
            elapsed=time.monotonic()-step_start
            rec={'step':update+1,'micros':micro_records,'grad_norm':float(norm),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                 'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'update_wall_seconds_including_audit':elapsed,
                 'max_host_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
            save_json(out/f'update{update+1}_hashes.json',{'gradients_after_clip':gradients,'parameters':model_hash(model),'optimizer':optimizer_hash(optimizer,named)})
            records.append(rec);save_json(out/'updates.json',records);status('running')
        phase='complete';status('passed')
        save_json(out/'result.json',{'status':'passed','contract':contract,'updates':records,'elapsed_seconds':time.monotonic()-start,'storage_summary':compact_storage.report(),'formal_training_authorized_by_this_probe':False})
    except Exception as exc:
        traceback.print_exc();failure={'status':'oom' if isinstance(exc,torch.cuda.OutOfMemoryError) else 'failed','phase':phase,'error':str(exc),
          'completed_updates':len(records),'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
          'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'max_host_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
        save_json(out/'result.json',failure);save_json(out/'status.json',failure);raise

if __name__=='__main__':main()
