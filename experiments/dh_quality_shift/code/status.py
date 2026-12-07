"""Read-only execution counts; does not inspect any quality scores."""
import json
import os
import time
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]


def main():
    path=ROOT/'runs/coordinator.json'
    state=json.loads(path.read_text()) if path.exists() else {'status':'not_started'}
    result={'coordinator':state,'status_read_epoch':time.time()}
    if 'pid' in state:
        try:
            os.kill(state['pid'],0)
            result['coordinator_pid_visible_alive']=True
        except ProcessLookupError:
            result['coordinator_pid_visible_alive']=False
            result['process_namespace_note']='A sandbox may hide host PIDs; validate from host terminal.'
        except PermissionError:
            result['coordinator_pid_visible_alive']='present_no_signal_permission'
    counts={}
    for experiment in ['A','B','next50','longseq']:
        for split in ['train','val','test','external']:
            base=ROOT/'runs'/experiment/split/'rows'
            if not base.exists():continue
            c=Counter();tau=Counter()
            for path in base.glob('*.json'):
                row=json.loads(path.read_text())
                c[row['version']]+=1
                tau.update(str(item['tau']) for item in row['candidates'])
            counts[f'{experiment}/{split}']={'version_records':dict(c),'candidate_records_by_tau':dict(tau)}
    result['coverage_so_far']=counts
    jobs=Counter()
    for path in (ROOT/'runs/jobs').glob('*.json'):
        jobs[json.loads(path.read_text())['status']]+=1
    result['jobs']=dict(jobs)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
