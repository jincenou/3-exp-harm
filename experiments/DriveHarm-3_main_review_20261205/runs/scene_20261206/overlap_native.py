"""Use spare GPU capacity for the first native jobs during serial A0 scoring."""
import asyncio
import argparse
import fcntl
import itertools
from functools import partial
from harmonizer_scene.evaluate import execute
from harmonizer_scene.prepare import RUN

async def work(item,split):
    gpu,(method,shard)=item
    if (RUN/f'native/{split}/{method}/complete_{shard}.json').exists():return
    await execute(f'overlap_native_{split}_{method}_{shard}',
        ['bash','run_scene.sh','-m','harmonizer_scene.native_worker','--split',split,'--method',method,'--shard',str(shard)],gpu)

async def main():
    p=argparse.ArgumentParser();p.add_argument('--group',choices=['initial','controls','experts'],default='initial')
    p.add_argument('--split',choices=['val','test'],default='val');args=p.parse_args()
    lock_name=('overlap_native.lock' if args.group=='initial' else f'overlap_native_{args.group}.lock') if args.split=='val' else f'overlap_native_test_{args.group}.lock'
    handle=(RUN/lock_name).open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    methods={'initial':('A0','common'),'controls':('uniform8','uniform16'),'experts':('E0','E1')}[args.group]
    tasks=map(partial(work,split=args.split),enumerate(itertools.product(methods,range(4))))
    result=await asyncio.gather(*tasks,return_exceptions=True)
    errors=list(filter(lambda x:isinstance(x,BaseException),result))
    if errors:raise RuntimeError(str(errors))
    print('NATIVE_OVERLAP_JOBS_COMPLETE',args.group,flush=True)

if __name__=='__main__':asyncio.run(main())
