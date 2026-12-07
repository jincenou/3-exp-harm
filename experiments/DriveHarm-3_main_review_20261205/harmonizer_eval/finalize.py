"""Finish existing six-timestep statistics, audit, and report without inference."""
import fcntl
import subprocess
import time
from .common import ROOT, RUN, read_json, save_json


def main():
    lock = (RUN / 'finalize.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = RUN / 'bootstrap/A_on_B_all.json'
    while not receipt.exists():
        command = ['ps', '-eo', 'comm,args']
        live = any(
            line.split(None, 1)[0].startswith('python')
            and 'harmonizer_eval.bootstrap' in line.split()
            and '--a-on-b' in line.split()
            for line in subprocess.check_output(command, text=True).splitlines()
            if line.strip()
        )
        if not live:
            raise RuntimeError('A_on_B_all is missing and no bootstrap process is live')
        save_json(RUN / 'finalize_queue.json', {'stage': 'waiting_for_existing_bootstrap', 'time': time.time()})
        time.sleep(10)
    for module, score in [('extra_analysis', True), ('audit', True), ('report', False)]:
        save_json(RUN / 'finalize_queue.json', {'stage': module, 'time': time.time()})
        command = ['bash', str(ROOT / 'run_eval.sh')]
        if score:
            command.append('--score')
        command += ['-m', 'harmonizer_eval.' + module]
        with (RUN / 'logs' / ('finalize_' + module + '.log')).open('a') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print('FINALIZE_COMPLETED', module, flush=True)
    assert read_json(RUN / 'audit/final_integrity.json')['status'] == 'passed'
    save_json(RUN / 'finalize_queue.json', {'stage': 'report_generated_visual_review_pending', 'time': time.time()})


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save_json(RUN / 'finalize_queue.json', {'stage': 'failed', 'time': time.time(), 'error': str(error)})
        raise
