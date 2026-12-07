"""Read-only concise experiment progress; never treat partial metrics as results."""
import json
import subprocess
from pathlib import Path

root=Path('/mnt/ojc/workplace2/dh_tau')
queue=root/'runs/queue.json'
result={'queue':json.loads(queue.read_text()) if queue.exists() else None,'single':{},'failed_jobs':[],'live_worker_checks':[]}
for split,total in [('val',1705),('test',1635)]:
    counts={str(t):len(list((root/f'runs/single/{split}/tau_{t}/rows').glob('*.json'))) for t in [50,100,175,250,350,500,750]}
    result['single'][split]=dict(expected_per_tau=total,completed_records=counts,total_completed=sum(counts.values()))
for marker in (root/'runs/jobs').glob('*.json'):
    value=json.loads(marker.read_text())
    if value.get('status')=='failed':result['failed_jobs'].append(dict(job=marker.stem,**value))
    if value.get('status')=='running' and value.get('pid'):
        probe=subprocess.run(['ps','-p',str(value['pid']),'-o','pid=,etime=,stat=,args='],capture_output=True,text=True)
        matching=probe.returncode==0 and '/mnt/ojc/workplace2/dh_tau' in probe.stdout
        result['live_worker_checks'].append(dict(job=marker.stem,pid=value['pid'],gpu=value.get('gpu'),
            matching_process_live=True if matching else None,ps_returncode=probe.returncode,
            observation='live_match' if matching else 'not_observed_in_current_process_namespace; recheck host before judging termination',
            process_status_fields=probe.stdout.split()[:3] if probe.stdout else []))
result['selections']={name:json.loads((root/'audit'/name).read_text()) if (root/'audit'/name).exists() else None
                      for name in ['selection.json','temporal_selection.json']}
print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
