"""Persistent coordinator: validation, locked choices, full inference, analysis."""
import asyncio
import os
import time
from .common import *


async def job(name,args,gpu):
    env=os.environ.copy();env['DH_EVAL_GPU']=str(gpu)
    path=RUN/'logs'/f'{name}.log'
    with path.open('a') as log:
        process=await asyncio.create_subprocess_exec('bash',str(ROOT/'run_eval.sh'),*args,
                  cwd=ROOT,env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
        result=await process.wait()
    if result:raise RuntimeError(f'{name} failed with code {result}; see {path}')


def status(stage,**extra):
    value={'stage':stage,'time':time.time(),'pid':os.getpid(),**extra}
    save_json(RUN/'queue.json',value);print(json.dumps(value),flush=True)


async def main():
    import fcntl
    lock=(RUN/'coordinator.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    workers=8
    status('validation_inference')
    await asyncio.gather(*(job(f'val_{rank}', ['-m','harmonizer_eval.worker','--phase','val','--rank',str(rank),'--workers',str(workers)],rank) for rank in range(workers)))
    status('validation_selection')
    await job('selection',['--score','-m','harmonizer_eval.analyze','--select'],0)
    status('remaining_inference')
    await asyncio.gather(*(job(f'rest_{rank}', ['-m','harmonizer_eval.worker','--phase','rest','--rank',str(rank),'--workers',str(workers)],rank) for rank in range(workers)))
    status('point_analysis')
    await job('points',['--score','-m','harmonizer_eval.analyze'],0)
    status('bootstrap')
    # Small test/validation groups finish quickly because identical draw counts are reused.
    jobs=[5,6,3,4,7,8,0,1,2]
    sem=asyncio.Semaphore(workers)
    available=asyncio.Queue()
    for gpu in range(workers):available.put_nowait(gpu)
    async def bootstrap(group):
        async with sem:
            gpu=await available.get()
            try:await job(f'bootstrap_{group}',['--score','-m','harmonizer_eval.bootstrap',str(group)],gpu)
            finally:available.put_nowait(gpu)
    await asyncio.gather(*(bootstrap(group) for group in jobs))
    status('analysis_complete_report_pending')


if __name__=='__main__':
    try:asyncio.run(main())
    except Exception as error:
        status('failed',error=str(error));raise
