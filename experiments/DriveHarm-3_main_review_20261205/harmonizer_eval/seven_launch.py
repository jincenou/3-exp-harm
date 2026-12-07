"""Host scheduler: eight independent GPU feature workers, resumable by receipts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from .common import ROOT, read_json, save_json, sha

RUN=ROOT/'runs/seven_metrics_512x288_20261206'


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpus',type=int,nargs='+',default=list(range(8)));a=p.parse_args()
    lock=(RUN/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=sha(RUN/'evaluation/protocol.yaml')
    methods=[r['model_id'] for r in read_json(RUN/'evaluation/methods.json')]
    # Reference jobs and six long branches fill the first wave; remaining jobs refill immediately.
    jobs=['Input','GT']+methods
    queued=[];complete=[];failed=[];active={}
    for method in jobs:
        receipt=RUN/'methods'/method/'complete.json'
        if receipt.exists():
            r=read_json(receipt);assert r['protocol_sha256']==protocol
            for name,expected in r['artifacts'].items():assert sha(receipt.parent/name)==expected
            complete.append(method)
        else:queued.append(method)
    while queued or active:
        for gpu in a.gpus:
            if gpu in active or not queued:continue
            method=queued.pop(0);log=(RUN/'logs'/f'{method}.log').open('a')
            env=dict(os.environ,DH_EVAL_GPU=str(gpu))
            process=subprocess.Popen(['bash',str(ROOT/'run_eval.sh'),'--score','-m','harmonizer_eval.seven_worker','--method',method],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            active[gpu]=(process,method,log,time.time());print('START',gpu,method,process.pid,flush=True)
        for gpu,(process,method,log,started) in list(active.items()):
            code=process.poll()
            if code is None:continue
            log.close();del active[gpu]
            receipt=RUN/'methods'/method/'complete.json'
            if code==0 and receipt.exists():complete.append(method)
            else:failed.append({'method':method,'returncode':code,'log':str(RUN/'logs'/f'{method}.log')})
            print('END',gpu,method,code,flush=True)
        save_json(RUN/'queue.json',{'status':'running' if active or queued else ('failed' if failed else 'features_complete'),
            'protocol_sha256':protocol,'pending':queued,'active':{str(g):{'method':m,'pid':p.pid,'started_epoch':s} for g,(p,m,l,s) in active.items()},
            'complete':complete,'failed':failed})
        if queued or active:time.sleep(2)
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
