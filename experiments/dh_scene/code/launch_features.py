"""Async GPU-shard orchestration; each encoder process owns one assigned GPU."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import time

ROOT=Path('/mnt/ojc/workplace2/dh_scene')

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['harmonizer','daclip'],required=True)
    parser.add_argument('--gpus',nargs='+',required=True)
    parser.add_argument('--batch',type=int,default=1)
    parser.add_argument('--out',default=None)
    args=parser.parse_args()
    async def shard(index,gpu):
        suffix=[str(ROOT/'code/features.py'),'--backend',args.backend,'--manifests',str(ROOT/'data/preliminary_train.jsonl'),str(ROOT/'data/preliminary_val.jsonl'),'--out',args.out or str(ROOT/'features'/args.backend),'--shard',str(index),'--shards',str(len(args.gpus)),'--batch',str(args.batch),'--workers','4']
        env=dict(os.environ,PYTHONNOUSERSITE='1',OMP_NUM_THREADS='4')
        command=[str(ROOT/'run.sh'),*suffix]
        env['SCENE_GPUS']=gpu
        started=time.time()
        tag=Path(args.out).name if args.out else args.backend
        with (ROOT/f'logs/features_{tag}_{index:02d}.log').open('a') as log:
            process=await asyncio.create_subprocess_exec(*command,env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
            print(json.dumps({'backend':args.backend,'shard':index,'gpu':gpu,'pid':process.pid}),flush=True)
            result=await process.wait()
        value={'backend':args.backend,'shard':index,'gpu':gpu,'pid':process.pid,'exit_code':result,'seconds':time.time()-started}
        (ROOT/f'logs/features_{tag}_{index:02d}.exit.json').write_text(json.dumps(value,indent=2)+'\n')
        return value
    result=await asyncio.gather(*(shard(index,gpu) for index,gpu in enumerate(args.gpus)))
    print(json.dumps(result),flush=True)
    if any(item['exit_code'] for item in result):
        raise SystemExit(1)

if __name__=='__main__':
    asyncio.run(main())
