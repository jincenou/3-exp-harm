"""Resource-aware asynchronous subprocess orchestration; fail on any error."""
import asyncio
import json
import os
import time
from pathlib import Path
from provenance import locked,validate_evaluation

ROOT=Path('/mnt/ojc/workplace2/dh_moe')

def status(stage,**extra):
    value=dict(stage=stage,time=time.time(),**extra)
    (ROOT/'runs/queue.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps(value,allow_nan=False),flush=True)

async def command(name,args,gpus):
    env=dict(os.environ,DH_GPUS=gpus)
    with (ROOT/'logs'/f'{name}.log').open('a') as log:
        proc=await asyncio.create_subprocess_exec(str(ROOT/'run.sh'),*args,stdout=log,stderr=asyncio.subprocess.STDOUT,env=env)
        status('running',job=name,pid=proc.pid)
        code=await proc.wait()
        if code:raise RuntimeError(f'{name} exited with {code}; see logs/{name}.log')

async def wait_resources(gpu):
    while True:
        proc=await asyncio.create_subprocess_exec('nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits',stdout=asyncio.subprocess.PIPE)
        output,_=await proc.communicate()
        if proc.returncode:raise RuntimeError('GPU query failed')
        free={int(line.split(',')[0]):int(line.split(',')[1]) for line in output.decode().strip().splitlines()}
        if free[gpu]>=18000:return
        status('waiting_for_gpu_memory',gpu=gpu,free_mib=free[gpu],required_each_mib=18000)
        await asyncio.sleep(60)

async def train(method):
    gpu=json.loads((ROOT/'config.json').read_text())['concurrent_methods'][method]
    current=ROOT/'runs'/method/'status.json'
    if current.exists() and json.loads(current.read_text())['status']=='complete' and (ROOT/'runs'/method/'final.pt').exists():return
    await wait_resources(gpu)
    args=['-m','torch.distributed.run','--nnodes=1','--nproc_per_node=1','--master-addr=127.0.0.1','--master-port=29531',
          'code/train.py','--method',method,'--trial',method]
    if (ROOT/'runs'/method/'latest.pt').exists():args.append('--resume')
    await command('train_'+method,args,f'device={gpu}')

async def evaluate(method,split,mean=False):
    label=method+('_mean' if mean else '')
    if (ROOT/'runs/evaluation'/split/label/'summary.json').exists():
        validate_evaluation(ROOT,split,label)
        return
    args=['code/evaluate.py','--method',method,'--split',split]
    if method!='B0':args+=['--checkpoint',str(ROOT/'runs'/method/'final.pt')]
    if mean:args.append('--mean-gate')
    await command('eval_'+split+'_'+label,args,'device=1')

async def main():
    locked(ROOT)
    ready=json.loads((ROOT/'audit/ready.json').read_text())
    assert ready['approved_for_pilot'] is True
    assert json.loads((ROOT/'audit/smoke.json').read_text())['status']=='passed'
    await asyncio.gather(train('B1'),train('B2'),train('B3'))
    await evaluate('B0','test')
    await evaluate('B1','test')
    await evaluate('B2','test')
    await evaluate('B3','test')
    await evaluate('B3','val')
    await evaluate('B3','val',True)
    await command('compare',['code/compare.py'],'device=1')
    status('complete')

if __name__=='__main__':
    try:asyncio.run(main())
    except Exception as error:
        status('failed',error=str(error));raise
