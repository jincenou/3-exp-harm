"""Wait for the live scan pipeline, then build verifiable deliverables for review."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text())


def state(status,**extra):
    value=dict(status=status,pid=os.getpid(),updated=time.time(),**extra)
    path=ROOT/'runs/finalize.json';tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
    print(json.dumps(value),flush=True)


def run(name,args):
    state('running',step=name,args=args)
    with (ROOT/'logs'/f'finalize_{name}.log').open('a') as log:
        result=subprocess.run(args,cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{name} exited {result.returncode}; see its log')


def main():
    lock=(ROOT/'runs/finalize.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        while True:
            scan=read(ROOT/'runs/coordinator.json')
            if scan['status']=='gpu_stages_complete':break
            if scan['status']=='failed':raise RuntimeError('Scan coordinator failed; preserve workers and inspect actual processes')
            try:os.kill(scan['pid'],0)
            except ProcessLookupError:raise RuntimeError('Coordinator PID is missing in host namespace; inspect jobs before resuming')
            state('waiting_for_scan',scan_pid=scan['pid'],queued=scan.get('queued'))
            time.sleep(60)
        run('A_test_coarse_B_support',['python3','code/analyze_shift.py','--experiment','A','--phase','report','--manifest','manifests/A_all.jsonl','--grid','coarse','--split','test','--cohort','manifests/B_visible.jsonl'])
        run('A_all_coarse_B_support',['python3','code/analyze_shift.py','--experiment','A','--phase','report','--manifest','manifests/A_all.jsonl','--grid','coarse','--split','all','--cohort','manifests/B_visible.jsonl'])
        run('zero_reuse',['python3','code/zero_edit_supplement.py','reuse'])
        run('zero_summary',['python3','code/zero_edit_supplement.py','summarize'])
        run('longseq',['python3','code/analyze_longseq.py'])
        run('visual_prepare',['python3','code/visual_cases.py','prepare'])
        # The scan pool has finished. Respect shared headroom for the small rerender.
        while True:
            out=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
            if int(out.strip())>=18000:break
            state('waiting_for_visual_gpu0',free_mib=int(out.strip()));time.sleep(30)
        env=os.environ.copy();env['DH_GPUS']='device=0';os.environ.update({'DH_GPUS':'device=0'})
        run('visual_render',['bash','run.sh','code/visual_cases.py','render'])
        run('report',['bash','run.sh','code/build_report.py'])
        run('analysis_verify',['python3','code/verify_analysis.py','--require-final'])
        run('final_integrity',['python3','code/final_integrity.py'])
        state('ready_for_review',note='Full goal completion still requires reading the report and inspecting the actual figures.')
    except Exception as exc:
        state('failed',error=str(exc));raise


if __name__=='__main__':main()
