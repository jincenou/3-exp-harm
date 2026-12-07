"""Run approved supplemental analyses after the locked main results exist."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
import launch

ROOT=launch.ROOT

def read(path):return json.loads(path.read_text())

def status(stage,**extras):
    value=dict(stage=stage,time=time.time(),**extras)
    launch.save(ROOT/'runs/supplements.json',value);print(json.dumps(value),flush=True)

async def wait_main_single():
    status('waiting_for_main_single_report')
    while True:
        queue=read(ROOT/'runs/queue.json')
        if queue['stage']=='failed':raise RuntimeError('Main experiment failed; resolve before supplements')
        marker=ROOT/'runs/jobs/report_single.json'
        if marker.exists() and read(marker).get('status')=='complete':return
        await asyncio.sleep(30)

async def wait_main_complete():
    status('waiting_for_main_temporal_completion')
    while True:
        queue=read(ROOT/'runs/queue.json')
        if queue['stage']=='failed':raise RuntimeError('Main experiment failed; resolve before supplements')
        if queue['stage']=='complete':return
        await asyncio.sleep(30)

async def parallel(stage,jobs,required_free):
    status(stage,jobs=len(jobs))
    queue=asyncio.Queue()
    for job in jobs:queue.put_nowait(job)
    async def worker(gpu):
        while not queue.empty():
            if shutil.disk_usage(ROOT).free<10*1024**3:raise RuntimeError('Supplement scheduling stopped: <10GiB free disk')
            info=await launch.resources()
            if info[gpu]['free_mib']<required_free:
                await asyncio.sleep(30);continue
            try:name,args=queue.get_nowait()
            except asyncio.QueueEmpty:return
            await launch.run(name,args,gpu)
            queue.task_done()
    result=await asyncio.gather(*(worker(g) for g in range(8)),return_exceptions=True)
    for item in result:
        if isinstance(item,BaseException):raise item
    assert queue.empty()

async def main():
    assert read(ROOT/'audit/execution_approval.json')['execution_approved']
    await wait_main_single()
    await launch.run('extended_report',['code/extended_analysis.py','--report'],0)
    await wait_main_complete()
    await launch.run('temporal_diagnostics_report',['code/temporal_diagnostics.py','--report','--split','both'],0)
    for split in ['val','test']:
        jobs=[(f'controlled_{split}_{s}', ['code/controlled.py','--split',split,'--shard-index',s,'--shard-count',8]) for s in range(8)]
        await parallel('controlled_'+split,jobs,18000)
        if split=='val':await launch.run('controlled_select',['code/analyze_controlled.py','--select'],0)
    await launch.run('controlled_report',['code/analyze_controlled.py','--report'],0)
    jobs=[(f'regions_test_{s}',['code/region_diagnostics.py','--shard-index',s,'--shard-count',8]) for s in range(8)]
    await parallel('regions_test',jobs,8000)
    await launch.run('regions_report',['code/region_diagnostics.py','--report'],0)
    await launch.run('regions_visuals',['code/region_visuals.py'],0)
    status('complete_pending_final_review')

if __name__=='__main__':
    lock=(ROOT/'runs/supplements.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:asyncio.run(main())
    except Exception as error:
        status('failed',error=str(error));raise
