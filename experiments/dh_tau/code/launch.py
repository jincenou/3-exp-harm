"""Approved eight-GPU shared-resource pipeline; frozen numerical protocol."""
import asyncio
import fcntl
import hashlib
import json
import os
import time
import shutil
from pathlib import Path

ROOT=Path('/mnt/ojc/workplace2/dh_tau')
GRID=[50,100,175,250,350,500,750]
GPUS=list(range(8))
SHARDS=16

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def status(stage,**extra):
    value=dict(stage=stage,time_utc_epoch=time.time(),**extra)
    save(ROOT/'runs/queue.json',value)
    print(json.dumps(value),flush=True)

async def resources():
    proc=await asyncio.create_subprocess_exec('nvidia-smi','--query-gpu=index,uuid,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits',stdout=asyncio.subprocess.PIPE)
    output,_=await proc.communicate()
    if proc.returncode:raise RuntimeError('GPU query failed')
    app=await asyncio.create_subprocess_exec('nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits',stdout=asyncio.subprocess.PIPE)
    apps,_=await app.communicate()
    if app.returncode:raise RuntimeError('GPU process query failed')
    busy={line.split(',')[0].strip() for line in apps.decode().strip().splitlines() if line.strip()}
    return {int(a):dict(uuid=b.strip(),free_mib=int(c),used_mib=int(d),utilization=int(e),compute_process_present=b.strip() in busy)
            for a,b,c,d,e in (line.split(',') for line in output.decode().strip().splitlines())}

async def run(name,args,gpu):
    identity=dict(args=args,script_sha256=sha(ROOT/args[0]),core_sha256=sha(ROOT/'code/core.py'),
                  protocol_sha256=sha(ROOT/'audit/protocol.json'))
    marker=ROOT/'runs/jobs'/f'{name}.json'
    if marker.exists():
        existing=json.loads(marker.read_text())
        if existing.get('status')=='complete' and existing.get('identity')==identity:return
    env=dict(os.environ,DH_GPUS=f'device={gpu}',DH_TIMESTEP_AUDIT_LOG=str(ROOT/'logs/runtime'/f'{name}.jsonl'))
    with (ROOT/'logs'/f'{name}.log').open('a') as log:
        proc=await asyncio.create_subprocess_exec(str(ROOT/'run.sh'),*map(str,args),env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
        save(marker,dict(status='running',pid=proc.pid,gpu=gpu,identity=identity,started=time.time()))
        print(json.dumps(dict(event='start',job=name,gpu=gpu,pid=proc.pid)),flush=True)
        result=await proc.wait()
    save(marker,dict(status='complete' if result==0 else 'failed',returncode=result,gpu=gpu,identity=identity,finished=time.time()))
    if result:raise RuntimeError(f'{name} exited {result}; see logs/{name}.log')
    print(json.dumps(dict(event='complete',job=name,gpu=gpu)),flush=True)

async def stage(name,jobs):
    status(name,jobs=len(jobs),gpus=GPUS)
    queue=asyncio.Queue()
    for job in jobs:queue.put_nowait(job)
    async def worker(gpu):
        last_report=0
        while not queue.empty():
            info=await resources()
            required=26000 if name.startswith('temporal_') else 18000
            if shutil.disk_usage(ROOT).free<10*1024**3:
                raise RuntimeError('Less than 10 GiB free disk; preserve results and stop scheduling')
            if info[gpu]['free_mib']<required:
                if time.time()-last_report>300:
                    print(json.dumps(dict(event='wait_free_memory',gpu=gpu,info=info[gpu],required_free_mib=required)),flush=True);last_report=time.time()
                await asyncio.sleep(30);continue
            try:job,args=queue.get_nowait()
            except asyncio.QueueEmpty:return
            await run(job,args,gpu)
            queue.task_done()
    outcomes=await asyncio.gather(*(worker(gpu) for gpu in GPUS),return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome,BaseException):raise outcome
    assert queue.empty()

def single_jobs(split):
    return [(f'single_{split}_{s:02d}',['code/scan.py','--split',split,'--shard-index',s,'--shard-count',SHARDS]) for s in range(SHARDS)]

def temporal_jobs(split,baseline=False):
    jobs=[]
    combinations=[('B',250)] if baseline else [('B',t) for t in GRID if t!=250]+[('A',t) for t in GRID]
    for protocol,tau in combinations:
        for s in range(8):
            jobs.append((f'temporal_{split}_{protocol}_{tau}_{s}_of8',['code/temporal.py','--split',split,'--protocol',protocol,'--tau',tau,'--shard-index',s,'--shard-count',8]))
    return jobs

async def main():
    approval=json.loads((ROOT/'audit/execution_approval.json').read_text())
    assert approval['execution_approved'] and approval['gpu_indices']==GPUS and approval['sharing_with_other_tasks']
    assert json.loads((ROOT/'audit/smoke.json').read_text())['status']=='passed'
    save(ROOT/'audit/scheduling.json',dict(gpus=GPUS,minimum_free_mib_single=18000,minimum_free_mib_temporal=26000,
        sharing_allowed=True,one_worker_per_gpu=True,minimum_free_disk_gib=10,
        process_policy='never stop, restart or modify other experiments',single_shards=SHARDS,temporal_shards=8,
        approval_sha256=sha(ROOT/'audit/execution_approval.json')))
    await stage('single_val',single_jobs('val'))
    await run('select_single',['code/analyze.py','--select'],4)
    await stage('single_test',single_jobs('test'))
    await run('report_single',['code/analyze.py','--report'],4)
    for protocol in ('B','A'):
        await stage('temporal_smoke_'+protocol,[(f'temporal_smoke_{protocol}',['code/temporal.py','--split','val','--protocol',protocol,'--tau',250,'--limit-sequences',1,'--limit-frames',5])])
    await stage('temporal_val_base',temporal_jobs('val',True))
    await stage('temporal_val_grid',temporal_jobs('val'))
    await run('select_temporal',['code/summarize_temporal.py','--select-only'],4)
    await stage('temporal_test_base',temporal_jobs('test',True))
    await stage('temporal_test_grid',temporal_jobs('test'))
    await run('report_temporal',['code/summarize_temporal.py'],4)
    status('complete')

if __name__=='__main__':
    lock=(ROOT/'runs/coordinator.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:asyncio.run(main())
    except Exception as error:
        status('failed',error=str(error));raise
