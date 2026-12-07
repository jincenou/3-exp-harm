"""Async GPU job queue for full native/shared evaluation and routing interventions."""
import asyncio
import fcntl
import json
import os
import shutil
import time
from pathlib import Path
from .freeze import BASE,RUN,read,sha


def record(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.part')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


async def execute(key,command,gpu=None):
    env=dict(os.environ)
    if gpu is not None:env.update(DH_RANK_GPUS=str(gpu),DH_EVAL_GPU=str(gpu),DH_RANK_JOB_NAME='rank_eval_'+key)
    log=RUN/'logs'/f'{key}.log';status=RUN/'evaluation_jobs'/f'{key}.json'
    with log.open('a') as output:
        proc=await asyncio.create_subprocess_exec(*command,cwd=BASE,env=env,stdout=output,stderr=asyncio.subprocess.STDOUT)
        record(status,{'status':'running','pid':proc.pid,'gpu':gpu,'command':command,'started_unix':time.time()})
        result=await proc.wait()
    record(status,{'status':'complete' if result==0 else 'failed','exit_code':result,'gpu':gpu,'command':command,'ended_unix':time.time()})
    if result:raise RuntimeError(f'Evaluation job {key} failed; see {log}')
    print('EVALUATION_JOB_COMPLETE',key,flush=True)


async def settled(tasks):
    results=await asyncio.gather(*tasks,return_exceptions=True)
    errors=[r for r in results if isinstance(r,BaseException)]
    if errors:raise RuntimeError('Evaluation jobs failed after other active jobs settled: '+repr(errors))


async def main():
    handle=(RUN/'evaluation.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=read(RUN/'evaluation_plan.json')
    for name,expected in plan['source_sha256'].items():
        if sha(BASE/name)!=expected:raise RuntimeError('Sealed evaluation code changed: '+name)
    await execute('audit_training',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_rank.audit_training'])
    if read(RUN/'audit/native_reference_reuse.json')['status']!='passed':raise RuntimeError('Native reference reuse is not verified')
    if read(RUN/'audit/intervention_preflight.json')['uniform_null_control_error']!=0:raise RuntimeError('Intervention null control failed')
    if shutil.disk_usage(RUN).free<24*(1<<30):raise RuntimeError('Need 24 GiB for complete predictions before launching this phase')
    slots=asyncio.Queue()
    for gpu in range(8):slots.put_nowait(gpu)
    async def job(key,command,receipt):
        if receipt.exists() and read(receipt)['status']=='complete':
            print('REUSE_JOB',key,flush=True);return
        gpu=await slots.get()
        try:await execute(key,command,gpu)
        finally:slots.put_nowait(gpu)
    tasks=[]
    for mode in ('static','strength','rank'):
        for split in ('val','test'):
            key=f'native_{split}_{mode}'
            tasks.append(job(key,['bash','run_rank.sh','-m','harmonizer_rank.native_worker','--method',mode,'--split',split],
                             RUN/f'native_1024/{split}/{mode}/complete_0.json'))
    for mode in ('U','static','strength','rank'):
        for shard in range(2):
            key=f'shared_{mode}_{shard}'
            tasks.append(job(key,['bash','run_eval.sh','-m','harmonizer_rank.shared_worker','--method',mode,'--shard',str(shard),'--shards','2'],
                             RUN/f'shared_512/{mode}/complete_{shard}.json'))
    await settled(tasks)
    # Postprocessing uses the fixed scoring environment outside this supervisor.
    await execute('collect_shared',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_rank.collect_shared'])
    await execute('native_report',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_rank.report','--part','native'])
    tasks=[]
    for mode in ('U','static','strength','rank'):
        dest=RUN/'shared_512'/mode
        async def score_mode(mode=mode,dest=dest):
            await job('core_'+mode,['bash','run_eval.sh','--score','-m','harmonizer_eval.score_predictions',
                '--manifest',str(dest/'scoring_manifest.jsonl'),'--model-card',str(dest/'model_card.json'),
                '--output',str(dest/'scores'),'--scene-bootstrap'],dest/'scores/summary.json')
            await job('extensions_'+mode,['bash','run_eval.sh','--score','-m','harmonizer_eval.score_extensions',
                '--manifest',str(dest/'scoring_manifest.jsonl'),'--core-scores',str(dest/'scores'),
                '--clips',str(BASE/'runs/shared_extensions_512x288_20261205/clips.jsonl'),
                '--output',str(dest/'extensions')],dest/'extensions/summary.json')
        tasks.append(score_mode())
    async def interventions():
        if not (RUN/'audit/intervention_calibration.json').exists():
            gpu=await slots.get()
            try:await execute('intervention_calibration',['bash','run_rank.sh','-m','harmonizer_rank.diagnostics','--action','calibrate'],gpu)
            finally:slots.put_nowait(gpu)
        configs=[('normal','all')]+[(mode,layer) for mode in ('uniform','global','shift','matched_norm') for layer in ('4','9','14','19','all')]
        # Each intervention covers the full validation set; single layers precede the joint case.
        for mode,layer in configs:
            name=mode if mode=='normal' else f'{mode}_{layer}'
            await settled([job('diag_'+name+f'_{shard}',[
                'bash','run_rank.sh','-m','harmonizer_rank.diagnostics','--action','evaluate','--mode',mode,
                '--layer',layer,'--shard',str(shard),'--shards','8'],RUN/f'interventions/{name}/complete_{shard}.json') for shard in range(8)])
    tasks.append(interventions())
    await settled(tasks)
    await execute('final_report',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_rank.report','--part','all'])
    await execute('final_audit',[str(BASE/'.venv-score/bin/python'),'-m','harmonizer_rank.audit_results'])
    record(RUN/'evaluation_complete.json',{'status':'complete','completion_sha256':sha(RUN/'reports/completion.json')})
    print('FULL_EVALUATION_COMPLETE',flush=True)


if __name__=='__main__':asyncio.run(main())
