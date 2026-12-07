"""After existing score queues finish, run full paired reports without new inference."""
import argparse
from datetime import datetime,timezone
import fcntl
import os
import subprocess
import time
from .common import ROOT, read_json, save_json, sha

OUT=ROOT/'runs/unification_audit_20261205'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',type=int,default=4);a=parser.parse_args()
    handle=(OUT/'shared_finalization.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    code=ROOT/'harmonizer_eval/shared_comparison.py';expected=sha(code)
    jobs={'long':{'dependency':ROOT/'runs/shared_extensions_512x288_20261205/queue.json',
                  'receipt':ROOT/'runs/shared_long_512x288_20261205/reports/integrity.json'},
          'moe':{'dependency':ROOT/'runs/shared_moe_512x288_20261205/queue.json',
                 'receipt':ROOT/'runs/shared_moe_512x288_20261205/reports/integrity.json'}}
    status={'stage':'waiting_for_scores','code_sha256':expected,'launcher_sha256':sha(__file__),
            'jobs':{k:{'stage':'pending'} for k in jobs},'scope':'Result comparisons and integrity; whole-goal scientific/document review remains separate'}
    def save():
        status['updated_utc']=datetime.now(timezone.utc).isoformat();save_json(OUT/'shared_finalization_queue.json',status)
    save()
    while any(v['stage'] not in ('complete','failed') for v in status['jobs'].values()):
        for name,job in jobs.items():
            if status['jobs'][name]['stage'] in ('complete','failed'):continue
            assert sha(code)==expected,'Comparison source changed while finalization queued'
            if job['receipt'].exists():
                note=read_json(job['receipt'])
                assert note['status']=='passed' and note['scope']=='core_and_extensions' and note['code_sha256']==expected
                for p,h in note['reports'].items():assert sha(job['receipt'].parent/p)==h
                status['jobs'][name]={'stage':'complete','receipt':str(job['receipt'])};save();continue
            dependency=read_json(job['dependency'])
            if dependency['stage']=='failed':
                status['jobs'][name]={'stage':'failed','dependency':str(job['dependency']),'reason':'upstream failed; inspect logs, no automatic retry'};save();continue
            if dependency['stage']!='scores_complete_comparison_audit_pending':continue
            log=OUT/(name+'_comparison_full.log')
            status['jobs'][name]={'stage':'auditing_and_comparing','log':str(log)};status['stage']='running';save()
            print('SHARED_FINALIZATION_START',name,flush=True)
            cmd=['bash','run_eval.sh','--score','-m','harmonizer_eval.shared_comparison','--family',name]
            env=dict(os.environ,DH_EVAL_GPU=str(a.gpu),PYTHONDONTWRITEBYTECODE='1')
            with log.open('a') as stream:
                result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                status['jobs'][name]={'stage':'failed','exit_code':result.returncode,'log':str(log)}
            else:
                note=read_json(job['receipt']);assert note['status']=='passed' and note['scope']=='core_and_extensions'
                status['jobs'][name]={'stage':'complete','receipt':str(job['receipt'])}
            save();print('SHARED_FINALIZATION_RESULT',name,status['jobs'][name]['stage'],flush=True)
        if any(v['stage'] not in ('complete','failed') for v in status['jobs'].values()):time.sleep(20)
    status['stage']='failed' if any(v['stage']=='failed' for v in status['jobs'].values()) else 'comparisons_complete_scientific_review_pending'
    save()
    if status['stage']=='failed':raise RuntimeError(status)


if __name__=='__main__':main()
