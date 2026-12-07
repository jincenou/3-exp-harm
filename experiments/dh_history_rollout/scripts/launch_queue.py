#!/usr/bin/env python3
"""Host-side eight-GPU queue, one sequential condition job per device.

Every subprocess has an independent log. Existing upstream jobs are untouched.
Failed jobs stay failed and require explicit inspection before resuming.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading

ROOT = Path(__file__).resolve().parents[1]
LOCK = threading.Lock()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue', type=Path, required=True)
    p.add_argument('--gpus', nargs='+', type=int, default=list(range(8)))
    a = p.parse_args()
    queue = json.loads(a.queue.read_text())
    if any(j.get('status') == 'running' for j in queue['jobs']):
        raise RuntimeError('Queue has running records: inspect live subprocesses before restart')
    pending = [j for j in queue['jobs'] if j.get('status') not in ['complete']]
    # Resume is safe only because inference/evaluation revalidate immutable identities.
    def worker(gpu):
        while True:
            with LOCK:
                if not pending:
                    return
                job = pending.pop(0)
                if shutil.disk_usage(ROOT).free < 20 * 1024**3:
                    job.update(status='failed', error='disk reserve below 20 GiB')
                    save(a.queue, queue)
                    return
                job.update(status='running', gpu=gpu, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                save(a.queue, queue)
            env = dict(os.environ, DH_HISTORY_GPU=str(gpu))
            for stage, args in job['commands']:
                log = ROOT/'logs'/queue['name']/f"{job['id']}_{stage}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open('a') as handle:
                    command = [str(ROOT/'run.sh'), *args]
                    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                    with LOCK:
                        job.update(stage=stage, pid=proc.pid, log=str(log), command=command)
                        save(a.queue, queue)
                    rc = proc.wait()
                if rc:
                    with LOCK:
                        job.update(status='failed', returncode=rc)
                        save(a.queue, queue)
                    return
            with LOCK:
                job.update(status='complete', finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), returncode=0)
                save(a.queue, queue)
                print(json.dumps({'job':job['id'],'status':'complete','gpu':gpu}),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures = [pool.submit(worker,gpu) for gpu in a.gpus]
        for future in futures:
            future.result()
    queue['status'] = 'complete' if all(j['status']=='complete' for j in queue['jobs']) else 'incomplete'
    save(a.queue,queue)
    if queue['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
