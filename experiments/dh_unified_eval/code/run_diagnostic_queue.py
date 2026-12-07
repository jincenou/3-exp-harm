"""Parallel fixed-window LPIPS evaluations without new Harmonizer forwards."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import collections
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import threading

from run_core_queue import sha,save

ROOT=Path('/mnt/ojc/workplace2/dh_unified_eval')


def main():
    path=ROOT/'audit/diagnostic_queue_v1.json'
    with (ROOT/'audit/.diagnostic_queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists():raise FileExistsError('Queue exists; no automatic retry')
        verified=json.loads((ROOT.parent/'dh_history_rollout/trained_baseline/audit/long_inference_verification_v1.json').read_text())
        if verified['status']!='passed':raise ValueError('Unverified new inference')
        jobs=[]
        for family in ['trained','official']:
            for step,edit in [(30000,'multi'),(5000,'multi'),(5000,'none'),(30000,'none')]:
                for branch,reference in [('restart','gt'),('perturb','gt'),('perturb','clean')]:
                    jobs.append(dict(id=f'{family}_{branch}_{step}_{edit}_{reference}',family=family,
                        step=step,edit=edit,branch=branch,reference=reference,status='pending'))
        state=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            jobs=jobs,code_sha256=sha(__file__),metric_code_sha256=sha(ROOT/'code/diagnostic_lpips.py'))
        pending=queue.Queue()
        for job in jobs:pending.put(job)
        write_lock=threading.Lock()

        def persist():
            state['counts']=dict(collections.Counter(j['status'] for j in jobs));save(path,state)

        def worker(gpu):
            while True:
                try:job=pending.get_nowait()
                except queue.Empty:return
                command=['bash',str(ROOT/'run.sh'),'code/diagnostic_lpips.py','--family',job['family'],
                    '--step',str(job['step']),'--edit',job['edit'],'--branch',job['branch'],'--reference',job['reference']]
                logpath=ROOT/'logs'/f"diagnostic_{job['id']}.log"
                with logpath.open('a') as log:
                    proc=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'DH_UNIFIED_GPU':str(gpu)},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    with write_lock:
                        job.update(status='running',gpu=gpu,pid=proc.pid,log=str(logpath));persist()
                    code=proc.wait()
                with write_lock:
                    job.update(status='complete' if code==0 else 'failed',returncode=code);persist()
        persist()
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker,range(8)))
        state.update(status='finished',finished_utc=datetime.now(timezone.utc).isoformat());persist()


if __name__=='__main__':main()
