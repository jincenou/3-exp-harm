"""Resume the known pre-launch memory failure after the current queue releases its lock.

Does not terminate workers or retry numerical/runtime failures. Completed prediction
and metric receipts are verified by launch_moe before reuse. The finalizer is also
serialized so an already running long-sequence comparison is never duplicated.
"""
from datetime import datetime, timezone
import fcntl
import os
import subprocess
import sys
import time
from .common import ROOT, read_json, save_json, sha

AUDIT = ROOT / 'runs/unification_audit_20261205'
MOE = ROOT / 'runs/shared_moe_512x288_20261205'


def main():
    guard = (AUDIT / 'moe_recovery.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {'pid': os.getpid(), 'code_sha256': sha(__file__),
              'launcher_sha256': sha(ROOT / 'harmonizer_eval/launch_moe.py')}

    def update(stage, **extra):
        status.update(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        save_json(AUDIT / 'moe_recovery.json', status)
        print('MOE_RECOVERY', stage, flush=True)

    def wait_release(path, stage):
        update(stage)
        with path.open('a') as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(15)

    def run(module, args, logfile):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        with logfile.open('a') as stream:
            subprocess.run([sys.executable, '-u', '-m', module, *args],
                           cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                           check=True)

    try:
        wait_release(MOE / 'queue.lock', 'waiting_for_existing_moe_queue')
        queue = read_json(MOE / 'queue.json')
        if queue['stage'] != 'scores_complete_comparison_audit_pending':
            assert queue['stage'] == 'failed', queue
            errors = queue.get('errors', [])
            assert errors and all('insufficient free memory:' in error for error in errors), errors
            failed = [v for v in queue['methods'].values() if v['stage'] == 'failed']
            assert failed and all('insufficient free memory:' in v['error'] for v in failed), failed
            save_json(AUDIT / 'moe_resource_failure_before_recovery.json', queue)
            assert sha(ROOT / 'harmonizer_eval/launch_moe.py') == status['launcher_sha256']
            update('resuming_moe')
            run('harmonizer_eval.launch_moe', ['--gpus', '0', '1'], MOE / 'launcher.log')
        assert read_json(MOE / 'queue.json')['stage'] == 'scores_complete_comparison_audit_pending'
        wait_release(AUDIT / 'shared_finalization.lock', 'waiting_for_existing_finalizer')
        update('finalizing_all_metrics')
        run('harmonizer_eval.finalize_shared', ['--gpu', '4'], AUDIT / 'shared_finalization.log')
        assert read_json(AUDIT / 'shared_finalization_queue.json')['stage'] == 'comparisons_complete_scientific_review_pending'
        update('complete_scientific_review_pending')
    except Exception as error:
        update('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
