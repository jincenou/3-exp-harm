"""Start remaining CPU analyses as soon as exact feature subsets are complete."""
import asyncio,fcntl,json,os,time
from pathlib import Path
BASE=Path('/mnt/ojc/workplace2/dh_scene_tau');ROOT=BASE/'fid'
def save(obj):
 p=ROOT/'logs/statistics_coordinator.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2)+'\n');q.replace(p)
async def run(script,log,*args):
 with (ROOT/'logs'/log).open('a') as f:
  p=await asyncio.create_subprocess_exec('bash',str(ROOT/'run_cpu.sh'),f'fid/code/{script}',*args,cwd=BASE,stdout=f,stderr=asyncio.subprocess.STDOUT)
  rc=await p.wait();assert rc==0,(script,args,rc)
async def main():
 lock=(ROOT/'logs/statistics_coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 groups=[json.loads(s) for s in (ROOT/'audit/groups.jsonl').read_text().splitlines()]
 indices={g['group_id']:g['index']//32 for g in groups}
 aliases=[json.loads(s) for s in (ROOT/'audit/aliases.jsonl').read_text().splitlines()]
 needs={exp:{indices[a['group_id']] for a in aliases if a['experiment']==exp} for exp in ['A','B','next50']}
 state={'status':'running','pid':os.getpid(),'started':time.time(),'finished':[],'active':{}}
 async def one(exp):
  required=needs[exp]
  while True:
   done={int(p.stem.split('_')[1]) for p in (ROOT/'features').glob('chunk_*.json')}
   state['active'][exp]={'status':'waiting_features','ready_chunks':len(done&required),'required_chunks':len(required)};save(state)
   if required<=done:break
   await asyncio.sleep(30)
  state['active'][exp]={'status':'analyzing'};save(state)
  await run('analyze.py',f'analysis_{exp}.log','--experiment',exp)
  state['active'][exp]={'status':'verifying'};save(state)
  await run('verify_results.py',f'verification_{exp}.log','--experiment',exp)
  state['active'].pop(exp);state['finished'].append(exp);save(state)
 async def next50():
  while not (ROOT/'reports/next50/summary.json').exists():
   state['active']['next50']={'status':'waiting_existing_analysis'};save(state);await asyncio.sleep(30)
  state['active']['next50']={'status':'verifying'};save(state)
  await run('verify_results.py','verification_next50.log','--experiment','next50')
  state['active'].pop('next50');state['finished'].append('next50');save(state)
 try:
  await asyncio.gather(next50(),one('B'),one('A'))
  state['active']['full']={'status':'merging_cached_analyses'};save(state)
  await run('analyze.py','analysis_full.log')
  state['active']['full']={'status':'verifying_full_results'};save(state)
  await run('verify_results.py','verification_full.log')
  state['active'].pop('full');state['finished'].append('full');state['status']='verified';state['finished_time']=time.time();save(state)
 except BaseException as e:
  state['status']='failed';state['error']=repr(e);save(state);raise
if __name__=='__main__':asyncio.run(main())
