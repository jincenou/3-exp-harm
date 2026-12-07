"""Persistent controlled training chain, with one exact ledger for all branches."""
import asyncio
import fcntl
import json
import os
import shutil
import time
from .prepare import BASE,RUN,CODE,sha

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)

async def command(key,args,gpus='0,1,2,3,4,5,6,7'):
    env=dict(os.environ,DH_SCENE_GPUS=gpus,DH_SCENE_JOB_NAME='dh_scene_'+key)
    with (RUN/'logs'/f'{key}.log').open('a') as log:
        p=await asyncio.create_subprocess_exec(*args,cwd=BASE,env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
        write(RUN/'queue.json',{'status':'running','stage':key,'pid':p.pid,'command':args,'gpu_ids':gpus,'updated':time.time()})
        result=await p.wait()
    if result:
        write(RUN/'queue.json',{'status':'failed','stage':key,'exit_code':result,'updated':time.time()})
        raise RuntimeError(key+' failed')

def training_command(mode,trial,engineering=False):
    args=['bash','run_scene.sh','-m','torch.distributed.run','--nnodes=1','--node_rank=0','--nproc_per_node=8',
          '--master_addr=127.0.0.1','--master_port=29646','--module','harmonizer_scene.train',
          '--config',str(CODE/f'configs/{mode}.json'),'--manifest',str(RUN/'data/train.jsonl'),
          '--ledger',str(RUN/f'data/{"common" if mode=="common" else "branch"}_ledger.jsonl'),'--trial',trial,'--workers','2']
    if mode!='common':args+=['--init',str(RUN/f'training/{"engineering_common/latest.pt" if engineering else "common/final.pt"}')]
    if engineering:args+=['--engineering','--max-updates','2']
    else:args+=['--val-manifest',str(RUN/'data/val.jsonl')]
    if (RUN/f'training/{trial}/latest.pt').exists():args.append('--resume')
    return args

async def main():
    lock=(RUN/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (RUN/'routing/test_report.json').exists():raise RuntimeError('Feature/classification stage must finish first')
    if json.loads((RUN/'audit/equivalence.json').read_text())['status']!='passed':raise RuntimeError('Equivalence gate not passed')
    protocol=json.loads((RUN/'protocol.json').read_text())
    for name,expected in protocol['data_sha256'].items():
        if sha(RUN/'data'/name)!=expected:raise RuntimeError('Frozen data changed')
    for mode,expected in protocol['config_sha256'].items():
        if sha(CODE/f'configs/{mode}.json')!=expected:raise RuntimeError('Frozen config changed')
    sources={str(p.relative_to(BASE)):sha(p) for p in sorted(CODE.rglob('*.py')) if '__pycache__' not in str(p)}
    seal=RUN/'audit/training_source.json'
    if seal.exists():
        old=json.loads(seal.read_text())
        for name in ['train.py','model.py','adapters.py','trace.py','vendor/pix2pix_turbo_harmonizer.py','vendor/uniform_adapters.py']:
            key='harmonizer_scene/'+name
            if old[key]!=sources[key]:raise RuntimeError('Sealed training implementation changed')
    else:write(seal,sources)
    for mode in ['common','bank','uniform16']:
        trial='engineering_'+mode;status=RUN/f'training/{trial}/status.json'
        done=status.exists() and json.loads(status.read_text())['step']==2
        if not done:await command(trial,training_command(mode,trial,True))
        notes=[json.loads((RUN/f'training/{trial}/rank{i}.json').read_text()) for i in range(8)]
        if len({n['gpu_uuid'] for n in notes})!=8 or any(n['actual_forward']['dit_calls']!=1 or not n['optimizer_updated'] for n in notes):
            raise RuntimeError('Eight-GPU engineering check failed')
    write(RUN/'audit/ddp.json',{'status':'passed','modes':['common','bank','uniform16'],'world_size':8,'updates_each':2,'same_checkpoint_hash_across_ranks':'enforced by trainer'})
    for mode in ['common','uniform8','uniform16','bank']:
        if shutil.disk_usage(RUN).free<8*(1<<30):raise RuntimeError('Less than 8 GiB free')
        status=RUN/f'training/{mode}/status.json'
        if status.exists() and json.loads(status.read_text())['status']=='complete':
            st=json.loads(status.read_text())
            if st['samples_consumed']!=protocol['samples_per_stage'] or st['step']!=protocol['updates_per_stage'] or st['engineering']:
                raise RuntimeError('Invalid completed formal stage')
        else:await command('train_'+mode,training_command(mode,mode))
        if not (RUN/f'training/{mode}/final.pt').exists():raise RuntimeError('Training did not finish its fixed budget')
    plan=RUN/'evaluation_plan.json'
    if not plan.exists():
        write(RUN/'queue.json',{'status':'training_complete_evaluation_plan_pending','updated':time.time()});return
    evaluation=json.loads(plan.read_text())
    for path,expected in evaluation['sources'].items():
        if sha(BASE/path)!=expected:raise RuntimeError('Evaluation implementation changed')
    await command('evaluation',evaluation['command'])
    write(RUN/'queue.json',{'status':'computation_complete','updated':time.time()})

if __name__=='__main__':asyncio.run(main())
