"""Durable single-GPU queue for reused-feature scene policy analysis."""
import argparse
from datetime import datetime, timezone
import fcntl
import os
import subprocess
import time
from .common import ROOT, sha, save_json

OUT = ROOT / 'runs/scene_type_512x288_20261205/versions/environment_conditions_v1'


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=7);args=p.parse_args()
    lock=(OUT/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'launcher.pid').write_text(str(os.getpid())+'\n')
    jobs=[('select',['select']),('points',['points'])]
    for job in ('A_test','B_test','A_on_B_test','next50_test'):
        for unit in ('scene','log'):jobs.append((job+'_'+unit,['bootstrap','--job',job,'--unit',unit]))
    state={'stage':'running','gpu':args.gpu,'launcher_sha256':sha(__file__),
           'scope':'three-class environment validation lock, fixed test policies, paired scene/log intervals; reused features only',
           'remaining_after_queue':['scientific report','final result integrity audit','unified handoff integration'],
           'jobs':{name:{'stage':'pending'} for name,_ in jobs}}
    def persist():
        state['updated_utc']=datetime.now(timezone.utc).isoformat();save_json(OUT/'queue.json',state)
    persist()
    for name,arguments in jobs:
        while True:
            query=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i',str(args.gpu)],text=True)
            if int(query.strip())>=18000:break
            state['jobs'][name]={'stage':'waiting_for_memory','required_free_mib':18000};persist();time.sleep(30)
        path=OUT/(name+'.log');env=os.environ.copy();env['DH_EVAL_GPU']=str(args.gpu)
        command=['bash','run_eval.sh','--score','-m','harmonizer_eval.environment_policy_eval',*arguments]
        with path.open('a') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            state['jobs'][name]={'stage':'running','pid':child.pid,'log':str(path)};persist()
            code=child.wait()
        state['jobs'][name].update(stage='complete' if code==0 else 'failed',exit_code=code);persist()
        if code:
            state['stage']='failed';persist();raise SystemExit(code)
    state['stage']='statistics_complete_report_audit_pending';persist()
    print('SCENE_POLICY_QUEUE_STATISTICS_COMPLETE',flush=True)


if __name__=='__main__':main()
