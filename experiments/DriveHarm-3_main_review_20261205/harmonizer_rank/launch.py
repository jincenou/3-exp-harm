"""Resumable tmux supervisor: exact training chain, then a sealed evaluation plan."""
import asyncio
import fcntl
import json
import os
import shutil
import time
from pathlib import Path
from .freeze import BASE,RUN,read,sha


def save(value):
    value['updated_unix']=time.time()
    p=RUN/'queue.json';temp=p.with_suffix('.part')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temp.replace(p)


async def command(key,args,env):
    log=RUN/'logs'/f'{key}.log'
    with log.open('a') as stream:
        process=await asyncio.create_subprocess_exec(*args,cwd=BASE,env=dict(os.environ,**env),stdout=stream,stderr=asyncio.subprocess.STDOUT)
        save({'status':'running','stage':key,'pid':process.pid,'command':args,'log':str(log)})
        print('START',key,process.pid,flush=True)
        code=await process.wait()
    if code:
        save({'status':'failed','stage':key,'exit_code':code,'log':str(log)})
        raise RuntimeError(f'{key} exited with {code}')
    print('DONE',key,flush=True)


async def main():
    lock=(RUN/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=read(RUN/'protocol.json')
    for name,expected in protocol['training_source_sha256'].items():
        if sha(BASE/'harmonizer_rank'/name)!=expected:raise RuntimeError('Frozen training source changed')
    for mode in ('static','strength','rank'):
        cfg=BASE/f'harmonizer_rank/configs/{mode}.json'
        if sha(cfg)!=protocol['config_sha256'][mode]:raise RuntimeError('Config changed')
        out=RUN/'training'/mode
        if (out/'status.json').exists() and read(out/'status.json')['status']=='complete':
            status=read(out/'status.json')
            if status['step']!=3208 or status['samples_consumed']!=25664 or status['engineering'] or not (out/'final.pt').exists():
                raise RuntimeError('Invalid complete training receipt')
            print('REUSE_COMPLETE',mode,flush=True)
            continue
        if shutil.disk_usage(RUN).free < 8*(1<<30):raise RuntimeError('Less than 8 GiB disk headroom')
        args=['bash','run_rank.sh','-m','torch.distributed.run','--nnodes=1','--node_rank=0','--nproc_per_node=8',
              '--master_addr=127.0.0.1','--master_port=29629','--module','harmonizer_rank.train',
              '--config',str(cfg),'--manifest',str(RUN/'data/train.jsonl'),
              '--ledger',str(RUN/'data/ledger_uniform_02.jsonl'),'--trial',mode,
              '--init',protocol['methods'][mode]['initial_adapter'],'--val-manifest',str(RUN/'data/val.jsonl'),'--workers','2']
        if (out/'latest.pt').exists():args.append('--resume')
        await command('train_'+mode,args,{'DH_RANK_GPUS':'0,1,2,3,4,5,6,7','DH_RANK_JOB_NAME':'dh_rank_'+mode})
        if read(out/'status.json')['status']!='complete':
            save({'status':'stopped_at_boundary','stage':'train_'+mode});return
    post=RUN/'evaluation_plan.json'
    if not post.exists():
        save({'status':'training_complete_evaluation_plan_pending','stage':'evaluation',
              'reason':'No unverified evaluation command will be executed; resume after plan sealing'})
        return
    plan=read(post)
    for name,expected in plan['source_sha256'].items():
        if sha(BASE/name)!=expected:raise RuntimeError('Evaluation source changed')
    await command('evaluation',plan['command'],{})
    audit=read(RUN/'reports/completion.json')
    if audit['status']!='passed':raise RuntimeError('Final full-goal audit did not pass')
    save({'status':'complete','stage':'complete','completion_sha256':sha(RUN/'reports/completion.json')})


if __name__=='__main__':asyncio.run(main())
