"""Read-only progress; live-process verification is separate via tmux/docker."""
from pathlib import Path
import json,time
ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau')
def main():
 state=json.loads((ROOT/'runs/coordinator.json').read_text())
 counts={}
 for exp in ['A','B','next50']:
  counts[exp]=sum(1 for _ in (ROOT/'runs'/exp).glob('*/rows/*.json'))
 progress=[json.loads(p.read_text()) for p in (ROOT/'runs/progress').glob('*.json')]
 rates=[]
 active=[]
 for gpu,job in state['active'].items():
  name=job['job'];exp=name.split('_')[1]
  matches=[p for p in progress if p['shard']==int(gpu) and Path(p['manifest']).name=={'A':'A_all.jsonl','B':'B_visible.jsonl','next50':'next50_all.jsonl'}[exp]]
  last=max(matches,key=lambda p:p['time']) if matches else None
  if last and time.time()-last['time']<120 and last['seconds']>0:
   rates.append(last['predictions_new']/last['seconds'])
  active.append(dict(gpu=int(gpu),job=name,container=job.get('container'),pid=job.get('pid'),
   progress=(dict(done=last['done'],total=last['total'],age_s=time.time()-last['time']) if last else None)))
 total=sum(counts.values());rate=sum(rates)
 result=dict(status=state['status'],coordinator_pid=state['pid'],heartbeat_age_s=time.time()-state['heartbeat'],
  completed400=total,expected400=48700,counts=counts,reused_candidates=194800,
  active=active,failed_jobs=state['failed_jobs'],estimated_remaining_inference_hours=(48700-total)/rate/3600 if rate else None,
  estimate_note='Based on latest active shard mean throughput; future dataset cost and shared GPU load may change.',
  process_note='State files alone do not prove liveness; verify named docker containers and tmux pane.')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()

