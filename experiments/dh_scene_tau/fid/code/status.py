import json,time
from collections import Counter
from pathlib import Path
r=Path(__file__).resolve().parents[1];now=time.time()
p=json.load(open(r/'audit/protocol.json'))
states=[f for f in [r/'logs/coordinator.json',r/'logs/coordinator_parallel.json'] if f.exists()]
state=json.load(open(max(states,key=lambda f:f.stat().st_mtime))) if states else {}
done=0;recent=0;earliest=now;methods=Counter();chunks=0
for f in (r/'features').glob('chunk_*.json'):
 j=json.load(open(f));n=len(j['group_ids']);done+=n;chunks+=1;mtime=f.stat().st_mtime
 earliest=min(earliest,mtime)
 if mtime>=now-300:recent+=n
 for row in j['records']:methods.update(row['methods'].values())
rate=recent/min(300,max(1,now-earliest)) if recent else 0
n=p['counts']['unique_input_gt_groups'];eta=(n-done)/rate/3600 if rate else None
print(json.dumps({'status':state.get('status','not_started'),'completed_unique_groups':done,
 'total_unique_groups':n,'percent':round(done/n*100,2),'completed_chunks':chunks,
 'equivalent_unique_candidate_images':done*5,'methods':dict(methods),
 'recent_groups_per_second':rate,'estimated_remaining_feature_hours':eta,
 'workers_per_gpu':state.get('workers_per_gpu',1),'active_workers':len(state.get('active',{})),
 'failed':state.get('failed',[]),'heartbeat_age_seconds':now-state.get('heartbeat',now)},ensure_ascii=False,indent=2))
