"""Eight shared GPUs, priority queues, development locks before confirmation scans."""
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT=Path('/mnt/ojc/workplace2/dh_quality_shift')
GRID=[50,100,175,250,350,500,750]


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def event(kind,**kwargs):
    obj=dict(event=kind,time=time.time(),**kwargs)
    print(json.dumps(obj),flush=True)
    with (ROOT/'logs/events.jsonl').open('a') as f:f.write(json.dumps(obj)+'\n')


async def resources():
    p=await asyncio.create_subprocess_exec('nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits',stdout=asyncio.subprocess.PIPE)
    out,_=await p.communicate()
    if p.returncode:raise RuntimeError('Cannot query live GPU resources')
    return {int(a):dict(free_mib=int(b),utilization=int(c))
            for a,b,c in (line.split(',') for line in out.decode().strip().splitlines())}


class Pool:
    def __init__(self):
        self.queue=asyncio.PriorityQueue();self.sequence=0;self.active={};self.workers=[];self.stop=False

    async def start(self):
        self.workers=[asyncio.create_task(self.worker(gpu)) for gpu in range(8)]

    async def submit(self,name,args,priority=0):
        future=asyncio.get_running_loop().create_future();self.sequence+=1
        await self.queue.put((priority,self.sequence,name,args,future))
        return future

    async def worker(self,gpu):
        while not self.stop:
            job=await self.queue.get()
            priority,seq,name,args,future=job
            try:
                marker=ROOT/'runs/jobs'/f'{name}.json'
                identity=dict(args=args,worker_sha256=sha(ROOT/'code/worker.py'),
                              engine_sha256=sha(ROOT/'code/engine.py'),smoke_sha256=sha(ROOT/'audit/smoke.json'),
                              manifest_sha256=sha(ROOT/args[args.index('--manifest')+1]))
                if marker.exists() and read(marker).get('status')=='complete':
                    assert read(marker)['identity']==identity,f'Stale completed job {name}'
                    future.set_result(None);continue
                waited=0
                while True:
                    info=(await resources())[gpu]
                    if info['free_mib']>=18000:break
                    if waited%10==0:event('wait_gpu_memory',job=name,gpu=gpu,info=info)
                    waited+=1;await asyncio.sleep(20)
                assert shutil.disk_usage(ROOT).free>10*1024**3,'Disk reserve below 10 GiB'
                env=dict(os.environ,DH_GPUS=f'device={gpu}')
                with (ROOT/'logs'/f'{name}.log').open('a') as log:
                    proc=await asyncio.create_subprocess_exec(str(ROOT/'run.sh'),*map(str,args),
                        env=env,stdout=log,stderr=asyncio.subprocess.STDOUT,cwd=str(ROOT))
                    self.active[gpu]=dict(job=name,pid=proc.pid,started=time.time())
                    save(marker,dict(status='running',gpu=gpu,pid=proc.pid,identity=identity,started=time.time()))
                    event('job_start',gpu=gpu,job=name,pid=proc.pid)
                    rc=await proc.wait()
                self.active.pop(gpu,None)
                save(marker,dict(status='complete' if rc==0 else 'failed',gpu=gpu,returncode=rc,
                                 identity=identity,finished=time.time()))
                if rc:raise RuntimeError(f'{name} failed ({rc}); logs/{name}.log')
                event('job_complete',gpu=gpu,job=name)
                future.set_result(None)
            except Exception as exc:
                event('job_failed',gpu=gpu,job=name,error=str(exc))
                if not future.done():future.set_exception(exc)
            finally:self.queue.task_done()

    async def stage(self,label,manifest,split,taus,shards,priority=0,selection=None):
        event('stage_start',stage=label,manifest=manifest,split=split,taus=taus,shards=shards)
        futures=[]
        for i in range(shards):
            args=['code/worker.py','--manifest',f'manifests/{manifest}.jsonl','--split',split,
                  '--shard-index',str(i),'--shard-count',str(shards),'--taus',*map(str,taus)]
            if selection:args+=['--require-selection',str(ROOT/'audit'/selection)]
            futures.append(await self.submit(f'{label}_{i:03d}',args,priority))
        await asyncio.gather(*futures)
        event('stage_complete',stage=label)


async def analyze(experiment,phase,manifest,grid='coarse',split=None,extra=()):
    args=['python3','code/analyze_shift.py','--experiment',experiment,'--phase',phase,
          '--manifest',f'manifests/{manifest}.jsonl','--grid',grid]
    if split:args+=['--split',split]
    args+=list(extra)
    label=f'analysis_{experiment}_{phase}_{grid}_{split or "default"}'
    with (ROOT/'logs'/f'{label}.log').open('a') as log:
        proc=await asyncio.create_subprocess_exec(*args,cwd=str(ROOT),stdout=log,stderr=asyncio.subprocess.STDOUT)
        rc=await proc.wait()
    if rc:raise RuntimeError(f'{label} failed; see log')
    event('analysis_complete',label=label)


async def develop(pool,experiment,manifest):
    await pool.stage(f'{experiment}_val_coarse',manifest,'val',GRID,32,priority=0)
    await analyze(experiment,'develop',manifest)
    refinement=read(ROOT/'audit'/f'refinement_{experiment}.json')
    additional=refinement['additional_candidates']
    if additional:
        await pool.stage(f'{experiment}_val_fine',manifest,'val',additional,32,priority=0)
    await analyze(experiment,'lock',manifest,grid='fine')
    return read(ROOT/'audit'/f'selection_{experiment}.json')


async def finish_experiment(pool,experiment,manifest,selection):
    await asyncio.gather(
        pool.stage(f'{experiment}_test_locked',manifest,'test',selection['grid'],32,priority=1,
                   selection=f'selection_{experiment}.json'),
        pool.stage(f'{experiment}_train_coarse',manifest,'train',GRID,96,priority=8))
    await analyze(experiment,'report',manifest,grid='fine',split='test')
    await analyze(experiment,'report',manifest,grid='coarse',split='test')
    await analyze(experiment,'report',manifest,grid='coarse',split='train')
    await analyze(experiment,'report',manifest,grid='coarse',split='all')
    if experiment=='A':
        await analyze('A','report',manifest,grid='fine',split='test',
                      extra=['--cohort','manifests/B_visible.jsonl'])
    else:
        await analyze('B','report',manifest,grid='fine',split='test',extra=['--exclude-semantic'])


async def next50(pool):
    await pool.stage('next50_coarse','next50_all','external',GRID,64,priority=6)
    await analyze('next50','next50','next50_all')


async def heartbeat(pool):
    while True:
        save(ROOT/'runs/coordinator.json',dict(status='running',pid=os.getpid(),updated=time.time(),
              active=pool.active,queued=pool.queue.qsize(),free_disk_bytes=shutil.disk_usage(ROOT).free))
        await asyncio.sleep(20)


async def main():
    assert read(ROOT/'audit/smoke.json')['status']=='passed'
    pool=Pool();await pool.start()
    beat=asyncio.create_task(heartbeat(pool))
    tasks=[]
    try:
        a=await develop(pool,'A','A_all')
        # Already locked A confirmation and the independent Next50 diagnostics can run
        # while B's own development scan chooses its separate task-specific policy.
        tasks.append(asyncio.create_task(finish_experiment(pool,'A','A_all',a)))
        tasks.append(asyncio.create_task(next50(pool)))
        b=await develop(pool,'B','B_visible')
        tasks.append(asyncio.create_task(finish_experiment(pool,'B','B_visible',b)))
        await asyncio.gather(*tasks)
        long_taus=sorted({250,a['a'],a['b'],a['c'],b['a'],b['b'],b['c']})
        save(ROOT/'audit/longseq_selection.json',dict(status='locked',taus=long_taus,
             source_A_sha256=sha(ROOT/'audit/selection_A.json'),
             source_B_sha256=sha(ROOT/'audit/selection_B.json'),history=0,
             policy_by_mode={'none':a,'multi':b},created=time.time()))
        await asyncio.gather(*(pool.stage(f'longseq_{s}_locked','longseq_all',s,long_taus,24,priority=0,
                              selection='longseq_selection.json') for s in ('train','test')))
        # Side diagnostics retain seven-point coverage, but never change main policies.
        await asyncio.gather(*(pool.stage(f'B_zero_nonidentical_{s}','B_zero_nonidentical',s,GRID,4,priority=0,
                              selection='selection_B.json') for s in ('train','val','test')))
        await asyncio.gather(*(pool.stage(f'B_one_sided_{s}','B_one_sided',s,GRID,1,priority=0,
                              selection='selection_B.json') for s in ('train','val','test')))
        event('all_gpu_stages_complete')
        save(ROOT/'runs/coordinator.json',dict(status='gpu_stages_complete',updated=time.time(),pid=os.getpid()))
    except Exception as exc:
        event('coordinator_error',error=str(exc))
        save(ROOT/'runs/coordinator.json',dict(status='failed',error=str(exc),updated=time.time(),
                                              active=pool.active,pid=os.getpid()))
        raise
    finally:
        beat.cancel()
        # Own subprocesses are allowed to finish; coordinator cancellation must not
        # claim that any already launched container is stopped.
        pool.stop=True
        for worker in pool.workers:
            if not pool.active:worker.cancel()


if __name__=='__main__':
    lock=(ROOT/'runs/coordinator.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    asyncio.run(main())
