"""Async GPU queue: full native comparison and the frozen common seven metrics."""
import asyncio
import fcntl
import json
import os
import shutil
import time
from .prepare import BASE,RUN

async def execute(key,args,gpu=None):
    if shutil.disk_usage(RUN).free<4*(1<<30):raise RuntimeError('Less than 4 GiB free before '+key)
    env=dict(os.environ)
    if gpu is not None:env.update(DH_SCENE_GPUS=str(gpu),DH_EVAL_GPU=str(gpu),DH_SCENE_JOB_NAME='scene_eval_'+key)
    dest=RUN/'evaluation_jobs'/f'{key}.json';dest.parent.mkdir(exist_ok=True)
    with (RUN/'logs'/f'{key}.log').open('a') as log:
        p=await asyncio.create_subprocess_exec(*args,cwd=BASE,env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
        dest.write_text(json.dumps({'status':'running','pid':p.pid,'gpu':gpu,'command':args,'started':time.time()},indent=2))
        code=await p.wait()
    dest.write_text(json.dumps({'status':'complete' if code==0 else 'failed','exit_code':code,'gpu':gpu,'command':args,'ended':time.time()},indent=2))
    if code:raise RuntimeError(key+' failed')

async def main():
    lock=(RUN/'evaluation.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for path in ['audit/data_files.json','audit/shared_preflight.json','audit/ddp.json']:
        if json.loads((RUN/path).read_text())['status']!='passed':raise RuntimeError('Missing preflight: '+path)
    slots=asyncio.Queue()
    for i in range(8):slots.put_nowait(i)
    async def job(key,args,receipt):
        if receipt.exists():return
        gpu=await slots.get()
        try:await execute(key,args,gpu)
        finally:slots.put_nowait(gpu)
    async def settled(tasks):
        result=await asyncio.gather(*tasks,return_exceptions=True)
        errors=[x for x in result if isinstance(x,BaseException)]
        if errors:raise RuntimeError(str(errors))
    await execute('reuse_a0',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_scene.seven','reuse-a0'])
    await settled([job(f'shared_{method}_{shard}',['bash','run_scene.sh','-m','harmonizer_scene.shared_worker','--method',method,'--shard',str(shard)],
                     RUN/f'shared/{method}/complete_{shard}.json') for method in ['common','uniform8','uniform16','E0','E1'] for shard in range(4)])
    await execute('collect_predictions',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_scene.collect'])
    await job('routing_execution',['bash','run_scene.sh','-m','harmonizer_scene.routing_check'],RUN/'audit/routing_execution.json')
    await execute('seven_register',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_scene.seven','register'])
    methods=['A0','common','uniform8','uniform16','E0','E1','known','predicted','swapped']
    async def score(method):
        dest=RUN/f'seven/methods/scene_{method}'
        await job('fid_'+method,['bash','run_eval.sh','--score','-m','harmonizer_scene.seven_core','--method',method],dest/'core/summary.json')
        await job('extensions_'+method,['bash','run_eval.sh','--score','-m','harmonizer_scene.seven','extensions','--method',method],dest/'extensions/summary.json')
        await job('seven_features_'+method,['bash','run_eval.sh','--score','-m','harmonizer_scene.seven','features','--method',method],dest/'complete.json')
        await job('asset_fid_'+method,['bash','run_eval.sh','--score','-m','harmonizer_scene.seven','asset-fid','--method',method],dest/'asset_fid.json')
    # Recheck the standard A0 predictions before starting new model metric jobs.
    await score('A0')
    await execute('standard_recheck',['bash','run_eval.sh','--score','-m','harmonizer_scene.reference_check'])
    await settled([score(m) for m in methods if m!='A0'])
    await execute('seven_collect',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_scene.seven_collect'])
    await settled([job(f'native_{split}_{method}_{shard}',['bash','run_scene.sh','-m','harmonizer_scene.native_worker','--split',split,'--method',method,'--shard',str(shard)],
               RUN/f'native/{split}/{method}/complete_{shard}.json') for split in ['val','test'] for method in ['A0','common','uniform8','uniform16','E0','E1'] for shard in range(4)])
    await execute('native_report',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_scene.native_report'])
    await execute('final_audit',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_scene.final_audit'])
    print('SCENE_EVALUATION_COMPUTATION_COMPLETE',flush=True)

if __name__=='__main__':asyncio.run(main())
