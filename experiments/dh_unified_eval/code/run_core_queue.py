"""Schedule resolved metrics on committed outputs; no inference or training."""
import collections
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path('/mnt/ojc/workplace2/dh_unified_eval')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def main():
    state_path = ROOT/'audit/core_queue_v1.json'
    with (ROOT/'audit/.core_queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_path.exists():
            raise RuntimeError('Queue already exists; inspect it rather than silently restarting')
        protocol = ROOT/'configs/core_metrics_v1.json'
        cfg = json.loads(protocol.read_text())
        witness = ROOT/'audit/core_engineering_verification_v1.json'
        checked = json.loads(witness.read_text())
        if checked['status'] != 'passed' or checked['protocol_sha256'] != sha(protocol):
            raise RuntimeError('Actual metric verification has not passed')
        rows = [json.loads(x) for x in Path(cfg['manifest']).read_text().splitlines()]
        sequences = sorted({r['sequence_id'] for r in rows})
        jobs = []

        def add(family, branch, step, edit, metrics):
            label = 'gt' if family == 'gt' else f'{family}_{branch}_step{step}_{edit}'
            for metric in metrics:
                jobs.append(dict(id=label+'_'+metric, label=label, family=family,
                    branch=branch, step=step, edit=edit, metric=metric, status='pending'))

        add('gt', 'A3', 30000, 'none', ['fid','fvd'])
        for step, edit in [(30000,'multi'),(5000,'multi'),(5000,'none'),(30000,'none')]:
            add('input', 'A3', step, edit, ['fid','fvd','lpips'])
            for branch in ['A3','A0','A1','A2']:
                for family in ['trained','official']:
                    add(family, branch, step, edit, ['fid','fvd','lpips'])
        state = dict(status='running', started_utc=now(), pid=os.getpid(),
            protocol_sha256=sha(protocol), engineering_receipt_sha256=sha(witness),
            launcher_sha256=sha(__file__), max_metric_workers=8,
            note='One metric worker per GPU, alongside existing inference; no automatic retries',
            jobs=jobs, aggregations={})
        active = {}
        aggregate = None
        began = time.monotonic()
        while True:
            for gpu, (proc, job, log) in list(active.items()):
                code = proc.poll()
                if code is not None:
                    log.close()
                    job.update(status='complete' if code == 0 else 'failed', returncode=code, finished_utc=now())
                    del active[gpu]
            if aggregate is not None:
                proc, label, log = aggregate
                code = proc.poll()
                if code is not None:
                    log.close()
                    state['aggregations'][label].update(status='complete' if code == 0 else 'failed',
                        returncode=code, finished_utc=now())
                    aggregate = None
            if shutil.disk_usage(ROOT).free < 8*2**30:
                state['launch_pause_reason'] = 'disk_free_under_8_GiB'
            else:
                state.pop('launch_pause_reason', None)
                for gpu in range(8):
                    if gpu in active:
                        continue
                    for job in jobs:
                        if job['status'] != 'pending':
                            continue
                        if job['family'] in cfg['prediction_families']:
                            base = Path(cfg['prediction_families'][job['family']]['root'])
                            paths = [base/s/f"step{job['step']}"/job['edit']/job['branch']/'summary.json' for s in sequences]
                            if any(not p.exists() or json.loads(p.read_text()).get('status')!='complete' for p in paths):
                                continue
                        command = ['bash', str(ROOT/'run.sh'), 'code/core_metrics.py',
                            '--family',job['family'],'--branch',job['branch'],'--step',str(job['step']),
                            '--edit',job['edit'],'--metric',job['metric']]
                        log_path = ROOT/'logs'/f"formal_{job['id']}.log"
                        log = log_path.open('a')
                        proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ,'DH_UNIFIED_GPU':str(gpu)},
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        job.update(status='running', gpu=gpu, pid=proc.pid, started_utc=now(),
                            log=str(log_path), command=command)
                        active[gpu] = (proc,job,log)
                        break
            refs = [j for j in jobs if j['family']=='gt']
            if aggregate is None and all(j['status']=='complete' for j in refs):
                labels = list(dict.fromkeys(j['label'] for j in jobs if j['family']!='gt'))
                for label in labels:
                    subset = [j for j in jobs if j['label']==label]
                    if label in state['aggregations'] or not all(j['status']=='complete' for j in subset):
                        continue
                    log_path = ROOT/'logs'/f'aggregate_{label}.log'
                    log = log_path.open('a')
                    cmd = ['bash',str(ROOT/'run.sh'),'code/aggregate_core.py','--labels',label]
                    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    state['aggregations'][label] = dict(status='running', pid=proc.pid, started_utc=now(),log=str(log_path))
                    aggregate = (proc,label,log)
                    break
            state.update(heartbeat_utc=now(), counts=dict(collections.Counter(j['status'] for j in jobs)))
            terminal = not active and aggregate is None and not any(j['status']=='pending' for j in jobs)
            if terminal or time.monotonic()-began > 21600:
                state.update(status='finished' if terminal else 'timeout_no_jobs_restarted', finished_utc=now())
                save(state_path,state)
                print(json.dumps({'status':state['status'],'counts':state['counts']}),flush=True)
                return
            save(state_path,state)
            time.sleep(5)


if __name__ == '__main__':
    main()
