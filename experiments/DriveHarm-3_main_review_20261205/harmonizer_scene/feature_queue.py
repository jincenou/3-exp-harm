"""Async eight-GPU feature extraction, classification, then locked test extraction."""
import asyncio
import fcntl
import json
import os
import time
from .prepare import BASE,RUN

async def execute(key,args,gpu=None):
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    if gpu is not None:env.update(DH_SCENE_GPUS=str(gpu),DH_SCENE_JOB_NAME='scene_'+key)
    path=RUN/'jobs'/f'{key}.json';path.parent.mkdir(exist_ok=True)
    with (RUN/'logs'/f'{key}.log').open('a') as log:
        p=await asyncio.create_subprocess_exec(*args,cwd=BASE,env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
        path.write_text(json.dumps({'status':'running','pid':p.pid,'gpu':gpu,'command':args,'started':time.time()},indent=2))
        code=await p.wait()
    path.write_text(json.dumps({'status':'complete' if code==0 else 'failed','exit_code':code,'gpu':gpu,'command':args,'ended':time.time()},indent=2))
    if code:raise RuntimeError(key+' failed; inspect log')

async def stage(name):
    results=await asyncio.gather(*(execute(name+f'_{i}',['bash','run_scene.sh','-m','harmonizer_scene.features','--stage',name,'--shard',str(i)],i) for i in range(8)),return_exceptions=True)
    if any(isinstance(x,BaseException) for x in results):raise RuntimeError(str(results))

async def main():
    lock=(RUN/'features.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    await stage('development')
    if not (RUN/'routing/lock.json').exists():
        await execute('router',['/mnt/ojc/miniconda3/envs/dh_scene_features/bin/python','-m','harmonizer_scene.router'])
    await stage('test')
    if not (RUN/'routing/test_report.json').exists():
        await execute('router_test',['/mnt/ojc/miniconda3/envs/dh_scene_features/bin/python','-m','harmonizer_scene.router','--test'])
    print('FEATURE_AND_ROUTER_COMPLETE',flush=True)

if __name__=='__main__':asyncio.run(main())
