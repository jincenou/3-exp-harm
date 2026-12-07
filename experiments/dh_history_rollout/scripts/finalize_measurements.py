#!/usr/bin/env python3
"""Wait for completed primary jobs, then make fresh complete long report tables.

This never launches inference/training, changes a queue, or retries a failed job.
"""
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'audit/measurement_report_status.json'

def state(status,**kw):
    data={'status':status,'pid':os.getpid(),'updated_utc':datetime.now(timezone.utc).isoformat(),**kw}
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(STATE)

def main():
    try:
        while True:
            queue=json.loads((ROOT/'runs/A_pipeline_queue_v1.json').read_text())
            failed=[j['id'] for j in queue['jobs'] if j['status']=='failed']
            if failed:raise RuntimeError(f'Primary jobs failed: {failed}')
            if queue['status']=='complete':
                if not all(j['status']=='complete' and j['returncode']==0 for j in queue['jobs']):
                    raise RuntimeError('Inconsistent complete queue')
                break
            state('waiting_for_complete_primary_queue',completed=sum(j['status']=='complete' for j in queue['jobs']),total=len(queue['jobs']))
            time.sleep(30)
        state('generating_long_metric_report')
        output=ROOT/'reports/metrics_long_v2'
        if output.exists():raise RuntimeError('Output already exists; refusing overwrite')
        env=dict(os.environ,DH_HISTORY_GPU='0')
        with (ROOT/'logs/report_metrics_long_v2.log').open('w') as log:
            subprocess.run([str(ROOT/'run.sh'),'scripts/report_metrics.py','--manifest','audit/data_long_v1_frames.jsonl',
                '--protocol','configs/protocol_v1.json','--evaluations','runs/evaluation_long_v1','--output','reports/metrics_long_v2'],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((output/'summary.json').read_text())
        if not result['complete_metric_and_diagnostic_coverage']:raise RuntimeError('Report has missing/unequal controls')
        state('generating_descriptive_tables',counts=result['counts'])
        subprocess.run(['/mnt/ojc/miniconda3/envs/harmonizer/bin/python',str(ROOT/'scripts/summarize_findings.py'),
            '--report',str(output),'--output',str(ROOT/'reports/findings_long_v1')],cwd=ROOT,check=True)
        state('complete',counts=result['counts'],report=str(output),findings=str(ROOT/'reports/findings_long_v1'))
    except BaseException as e:
        state('failed',error=repr(e));raise

if __name__=='__main__':main()
