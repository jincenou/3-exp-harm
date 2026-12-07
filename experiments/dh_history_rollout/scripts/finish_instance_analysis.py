#!/usr/bin/env python3
"""Run the existing CPU dispatcher, then verify all four instance result sets.

No inference, metric definition change, GPU access, or partial-result promotion.
"""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/mnt/ojc/miniconda3/envs/harmonizer/bin/python'
STATUS = ROOT / 'audit/instance_completion_status.json'
FROZEN = {
    'scripts/analyze_instances.py': 'd133a89e9adf77a2e3b3bd136d1a4f293d50a6595e003cc16e9c8e409b17f7fd',
    'configs/instance_analysis_v1.json': 'eac88dc833f55d87326f177c0d4696b6d31e8b9c0fea18e7e497df0214c08a26',
}

def update(status, **extra):
    value = {'status': status, 'pid': os.getpid(),
             'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), **extra}
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(STATUS)

def verify_definition():
    for name, expected in FROZEN.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Frozen instance definition changed: {name}')

def main():
    lock = (ROOT / 'runs/instance_completion.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        verify_definition()
        with (ROOT / 'logs/instance_dispatch_resume_20261203.log').open('a') as log:
            process = subprocess.Popen([PYTHON, '-u', str(ROOT / 'scripts/watch_instance_analysis.py')],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'})
            while process.poll() is None:
                update('dispatching_or_waiting', dispatcher_pid=process.pid, frozen_sha256=FROZEN)
                time.sleep(30)
            if process.returncode:
                raise RuntimeError(f'Instance dispatcher exited {process.returncode}')
        verify_definition()
        update('verifying_complete_results', frozen_sha256=FROZEN)
        with (ROOT / 'logs/instance_final_verification_20261203.log').open('w') as log:
            subprocess.run([PYTHON, str(ROOT / 'scripts/summarize_instances.py')], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((ROOT / 'reports/instances_v1/verification.json').read_text())
        if result['status'] != 'passed' or result['total_rows'] != 61240 or len(result['sequences']) != 4:
            raise ValueError('Final instance coverage is not exactly the planned four sequences')
        update('complete', rows=result['total_rows'], sequences=len(result['sequences']),
               zero_visible_rows=result['total_zero_visible_rows'], frozen_sha256=FROZEN,
               verification='reports/instances_v1/verification.json', report='reports/实例区域诊断结果.md')
    except BaseException as error:
        update('failed', error=repr(error), frozen_sha256=FROZEN)
        raise

if __name__ == '__main__':
    main()
