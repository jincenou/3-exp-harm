"""Start small complete-cohort statistics after the test coverage gate."""
import asyncio
from .common import *
from .launch import job


async def main():
    import fcntl
    lock=(RUN/'early_coordinator.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    required={r['id'] for r in lines(RUN/'manifests/records.jsonl') if r['split']=='test'}
    assert (RUN/'audit/selection_lock.json').exists()
    while True:
        seen={item for p in (RUN/'features/rest').glob('*.json') for item in read_json(p)['ids']}
        if required<=seen:break
        await asyncio.sleep(20)
    print('TEST_COVERAGE_COMPLETE',len(required),flush=True)
    await job('early_test',['--score','-m','harmonizer_eval.early_test'],0)
    jobs=[(5,False),(6,False),(6,True),(3,False),(4,False),(4,True)]
    await asyncio.gather(*(job('early_bootstrap_'+str(group)+('_A_on_B' if paired else ''),
        ['--score','-m','harmonizer_eval.bootstrap',str(group),*(['--a-on-b'] if paired else [])],gpu)
        for gpu,(group,paired) in enumerate(jobs)))
    print('EARLY_STATISTICS_COMPLETE',flush=True)


if __name__=='__main__':asyncio.run(main())
