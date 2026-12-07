"""Launch one resumable tau400 worker per shared GPU; preserve other workloads."""
import asyncio,fcntl,json,os,time,hashlib,shutil
from pathlib import Path
ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp')
 q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
STATE=dict(status='starting',pid=os.getpid(),started=time.time(),active={},complete_jobs=[],failed_jobs=[])
def state():save(ROOT/'runs/coordinator.json',dict(STATE,heartbeat=time.time()))
def event(kind,**values):
 x=dict(event=kind,time=time.time(),**values)
 print(json.dumps(x),flush=True)
 with (ROOT/'logs/coordinator_events.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
 state()
def verify():
 lock=read(ROOT/'audit/execution_lock.json')
 for name,value in lock['files'].items():assert sha(ROOT/name)==value,name
 smoke=read(ROOT/'audit/smoke.json')
 assert smoke['status']=='passed'
 assert smoke['worker_sha256']==sha(ROOT/'code/worker.py')
 assert smoke['protocol_sha256']==sha(ROOT/'audit/protocol.json')
async def command(*args):
 p=await asyncio.create_subprocess_exec(*args,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
 out,err=await p.communicate()
 return p.returncode,out.decode().strip(),err.decode().strip()
async def memory(gpu):
 rc,out,err=await command('nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits')
 if rc:raise RuntimeError(err or out)
 return int(out)
async def existing(name):
 rc,out,_=await command('docker','inspect','--format','{{.State.Running}}',name)
 return rc==0 and out=='true'
async def heartbeat():
 while STATE['status']=='running':
  state();await asyncio.sleep(20)
async def lane(gpu):
 sources=read(ROOT/'audit/protocol.json')['sources']
 for experiment in ['B','next50','A']:
  job=f'tau400_{experiment}_{gpu:02d}'
  container=f'dh_scene_tau_{experiment.lower()}_{gpu}'
  while await existing(container):
   STATE['active'][str(gpu)]=dict(job=job,container=container,status='observing_existing_container')
   state();await asyncio.sleep(30)
  while await memory(gpu)<18000:
   STATE['active'][str(gpu)]=dict(job=job,status='waiting_for_18GiB_free')
   state();await asyncio.sleep(30)
  verify();assert shutil.disk_usage(ROOT).free>10*1024**3
  args=['bash',str(ROOT/'run.sh'),'code/worker.py','--manifest',sources[experiment]['path'],
   '--shard-index',str(gpu),'--shard-count','8','--save-selected',str(ROOT/'audit/visual_keys.json')]
  env=dict(os.environ,DH_GPUS=f'device={gpu}',SCENE_TAU_JOB_NAME=container)
  with (ROOT/'logs'/f'{job}.log').open('a') as log:
   p=await asyncio.create_subprocess_exec(*args,cwd=ROOT,env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
   STATE['active'][str(gpu)]=dict(job=job,container=container,pid=p.pid,started=time.time(),status='running')
   event('job_start',gpu=gpu,job=job,container=container,pid=p.pid)
   rc=await p.wait()
  STATE['active'].pop(str(gpu),None)
  if rc:
   STATE['failed_jobs'].append(dict(job=job,returncode=rc))
   event('job_failed',gpu=gpu,job=job,returncode=rc)
   return
  STATE['complete_jobs'].append(job);event('job_complete',gpu=gpu,job=job)
async def main():
 verify()
 guard=(ROOT/'runs/coordinator.lock').open('a')
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 STATE['status']='running';event('started',gpus=list(range(8)),planned_predictions=48700)
 beat=asyncio.create_task(heartbeat())
 results=await asyncio.gather(*(lane(g) for g in range(8)),return_exceptions=True)
 for gpu,r in enumerate(results):
  if isinstance(r,BaseException):STATE['failed_jobs'].append(dict(gpu=gpu,error=repr(r)))
 STATE['status']='failed' if STATE['failed_jobs'] else 'inference_complete'
 STATE['finished']=time.time();state();beat.cancel()
 try:await beat
 except asyncio.CancelledError:pass
 if STATE['status']=='failed':raise RuntimeError(str(STATE['failed_jobs']))
 for script in ['code/assemble.py','code/analyze.py']:
  rc,out,err=await command('python3',str(ROOT/script))
  (ROOT/'logs'/(Path(script).stem+'.log')).write_text(out+'\n'+err)
  if rc:
   STATE['status']='analysis_failed';state();raise RuntimeError(script+': '+err)
 STATE['status']='metrics_and_analysis_complete';event('analysis_complete')
if __name__=='__main__':asyncio.run(main())

