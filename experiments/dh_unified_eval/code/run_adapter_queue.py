"""Rerun completed methods on common samples, then reuse shared metrics."""
import collections
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from run_core_queue import sha,save

ROOT=Path('/mnt/ojc/workplace2/dh_unified_eval')


def now():return datetime.now(timezone.utc).isoformat()


def main():
    state_path=ROOT/'audit/adapter_queue_v2.json'
    with (ROOT/'audit/.adapter_queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if state_path.exists():raise RuntimeError('Existing queue must be inspected before restarting')
        cfgpath=ROOT/'configs/existing_adapters_v2.json';cfg=json.loads(cfgpath.read_text())
        witness=json.loads((ROOT/'audit/adapter_runtime_v2.json').read_text())
        if witness['status']!='passed':raise RuntimeError('Baseline equivalence is not verified')
        for method in ['moe_B3','scene_routed']:
            root=ROOT/'engineering_adapters'/method/'shard_00'
            summary=json.loads((root/'summary.json').read_text())
            identity=json.loads((root/'identity.json').read_text())
            if summary['status']!='complete' or summary['frames']!=2 or not summary['engineering'] or identity['config_sha256']!=sha(cfgpath):
                raise ValueError('Actual weight loading/forward check has not passed')
        ordered=['scene_G_continue','scene_routed','moe_B1','moe_B2','moe_B3','scene_G','scene_E0','scene_E1','scene_mean','scene_permuted']
        if set(ordered)!=set(cfg['methods']):raise ValueError('Method family changed')
        jobs=[]
        for method in ordered:
            for shard in range(2):
                jobs.append(dict(id=f'{method}_infer_{shard}',stage='inference',method=method,shard=shard,status='pending'))
            for metric in ['fid','fvd','lpips']:
                jobs.append(dict(id=f'{method}_{metric}',stage='metric',method=method,metric=metric,status='pending'))
        state=dict(status='waiting_for_history_inference',started_utc=now(),pid=os.getpid(),
            config_sha256=sha(cfgpath),launcher_sha256=sha(__file__),jobs=jobs,aggregations={},
            max_workers=16,max_workers_per_gpu=2,new_training=False,no_automatic_retries=True)
        active={};aggregation=None;started=time.monotonic()
        while True:
            for slot,(proc,job,log) in list(active.items()):
                code=proc.poll()
                if code is not None:
                    log.close();job.update(status='complete' if code==0 else 'failed',returncode=code,finished_utc=now());del active[slot]
            if aggregation:
                proc,method,log=aggregation;code=proc.poll()
                if code is not None:
                    log.close();state['aggregations'][method].update(status='complete' if code==0 else 'failed',returncode=code,finished_utc=now());aggregation=None
            prior=json.loads((ROOT.parent/'dh_history_rollout/trained_baseline/configs/long_queue_v1.json').read_text())
            prior_done=all(j['status']=='complete' for j in prior['jobs'])
            if prior_done and shutil.disk_usage(ROOT).free>12*2**30:
                state['status']='running'
                for slot in range(16):
                    if slot in active:continue
                    for job in jobs:
                        if job['status']!='pending':continue
                        if job['stage']=='metric':
                            prerequisites=[j for j in jobs if j['method']==job['method'] and j['stage']=='inference']
                            if any(j['status']=='failed' for j in prerequisites):
                                job.update(status='blocked_by_failed_inference');continue
                            if not all(j['status']=='complete' for j in prerequisites):continue
                            command=['bash',str(ROOT/'run.sh'),'code/evaluate_existing_adapter.py','--method',job['method'],'--metric',job['metric']]
                        else:
                            command=['bash',str(ROOT/'run_inference.sh'),'code/infer_existing_adapter.py','--method',job['method'],'--shard',str(job['shard']),'--shards','2']
                        logpath=ROOT/'logs'/f"adapter_formal_{job['id']}.log";log=logpath.open('a');gpu=slot//2
                        proc=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'DH_UNIFIED_GPU':str(gpu)},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        job.update(status='running',gpu=gpu,pid=proc.pid,started_utc=now(),log=str(logpath),command=command)
                        active[slot]=(proc,job,log);break
            elif prior_done:
                state['status']='waiting_for_disk_reserve'
            if aggregation is None and all((ROOT/'results/gt'/m/'receipt.json').exists() for m in ['fid','fvd']):
                for method in ordered:
                    subset=[j for j in jobs if j['method']==method]
                    if method in state['aggregations'] or not all(j['status']=='complete' for j in subset):continue
                    logpath=ROOT/'logs'/f'aggregate_{method}_step30000_multi.log';log=logpath.open('a')
                    command=['bash',str(ROOT/'run.sh'),'code/aggregate_core.py','--labels',method+'_step30000_multi']
                    proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    state['aggregations'][method]=dict(status='running',pid=proc.pid,log=str(logpath),started_utc=now())
                    aggregation=(proc,method,log);break
            state.update(heartbeat_utc=now(),counts=dict(collections.Counter(j['status'] for j in jobs)),free_disk_gib=round(shutil.disk_usage(ROOT).free/2**30,2))
            terminal=not active and aggregation is None and not any(j['status']=='pending' for j in jobs)
            if terminal or time.monotonic()-started>21600:
                state.update(status='finished' if terminal else 'timeout_no_restart',finished_utc=now());save(state_path,state);return
            save(state_path,state);time.sleep(5)


if __name__=='__main__':main()
