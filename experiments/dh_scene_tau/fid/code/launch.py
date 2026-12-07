"""Eight shared-GPU resumable feature workers, isolated from other experiments."""
import asyncio, fcntl, hashlib, json, os, shutil, time
from pathlib import Path
BASE=Path('/mnt/ojc/workplace2/dh_scene_tau');ROOT=BASE/'fid'
STATE={'status':'starting','pid':os.getpid(),'started':time.time(),'active':{},'completed':[],'failed':[]}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save():
 p=ROOT/'logs/coordinator.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(STATE,heartbeat=time.time()),indent=2)+'\n');q.replace(p)
async def command(*args):
 p=await asyncio.create_subprocess_exec(*args,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
 out,err=await p.communicate();return p.returncode,out.decode().strip(),err.decode().strip()
def verify():
 s=json.load(open(ROOT/'audit/extraction_smoke.json'));assert s['status']=='passed'
 assert sha(ROOT/'code/extract.py')==s['identity']['worker_sha256']
 assert sha(ROOT/'audit/protocol.json')==s['identity']['protocol_sha256']
async def lane(gpu):
 name=f'dh_scene_fid_w{gpu}'
 while True:
  rc,out,err=await command('nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits')
  assert rc==0,err
  if int(out)>=12000:break
  STATE['active'][str(gpu)]={'status':'waiting_for_12GB_free'};save();await asyncio.sleep(20)
 verify();assert shutil.disk_usage(ROOT).free>8*1024**3
 env=dict(os.environ,DH_GPUS=f'device={gpu}',SCENE_TAU_JOB_NAME=name)
 with (ROOT/'logs'/f'worker_{gpu:02d}.log').open('a') as log:
  proc=await asyncio.create_subprocess_exec('bash',str(BASE/'run.sh'),'fid/code/extract.py','--worker',str(gpu),'--workers','8',cwd=BASE,env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
  STATE['active'][str(gpu)]={'status':'running','container':name,'pid':proc.pid,'started':time.time()};save()
  rc=await proc.wait()
 STATE['active'].pop(str(gpu),None)
 if rc:STATE['failed'].append({'worker':gpu,'returncode':rc})
 else:STATE['completed'].append(gpu)
 save()
async def heartbeat():
 while STATE['status']=='running':save();await asyncio.sleep(20)
async def main():
 guard=(ROOT/'logs/coordinator.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 verify();STATE['status']='running';save();beat=asyncio.create_task(heartbeat())
 results=await asyncio.gather(*(lane(i) for i in range(8)),return_exceptions=True)
 for i,r in enumerate(results):
  if isinstance(r,BaseException):STATE['failed'].append({'worker':i,'error':repr(r)})
 STATE['status']='failed' if STATE['failed'] else 'features_complete';STATE['finished']=time.time();save();beat.cancel()
 print(json.dumps(STATE),flush=True)
 if STATE['failed']:raise RuntimeError(STATE['failed'])
if __name__=='__main__':asyncio.run(main())
