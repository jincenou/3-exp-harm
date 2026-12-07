"""Observe recorded jobs only; never launches or retries training."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

RUN = Path(__file__).resolve().parents[1]


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2) + '\n')
    temp.replace(path)


def main():
    ticks = Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')', 1)[1].split()[19]
    save(RUN / 'monitor_identity.json', {'pid': os.getpid(), 'start_ticks': ticks, 'formal_training': False})
    state_file = RUN / 'monitor_status.json'
    finished = json.loads(state_file.read_text()).get('finished', {}) if state_file.exists() else {}
    while True:
        queue = json.loads((RUN / 'queue.json').read_text())
        active = []
        for row in queue:
            if row['id'] in finished:
                continue
            result = subprocess.run(['docker', 'inspect', '--format', '{{json .State}}', row['id']], capture_output=True, text=True)
            if result.returncode:
                # A failed observation is not terminal evidence. Recheck the same ID.
                active.append({'id': row['id'], 'observation_error': result.stderr})
                continue
            state = json.loads(result.stdout)
            if state['Running']:
                active.append({'id': row['id'], 'branch': row['branch'], 'pid': state['Pid']})
                continue
            log = subprocess.run(['docker', 'logs', row['id']], capture_output=True, text=True)
            (RUN / 'logs' / (row['branch'] + '.log')).write_text(log.stdout + log.stderr)
            completion_path = RUN / 'probes' / row['branch'] / 'completion.json'
            completion = json.loads(completion_path.read_text()) if completion_path.exists() else None
            item = {'branch': row['branch'], 'state': state, 'completion': completion}
            removal = subprocess.run(['docker', 'rm', row['id']], capture_output=True, text=True)
            item['recorded_stopped_container_removed'] = removal.returncode == 0
            finished[row['id']] = item
        save(state_file, {'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          'state': 'running' if active else 'all_recorded_jobs_terminal',
                          'active': active, 'finished': finished, 'formal_training': False})
        if not active:
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
