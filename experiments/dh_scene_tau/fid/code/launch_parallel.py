"""Two resumable dispatchers per GPU, sharing disjoint locked chunks."""
import asyncio, fcntl, hashlib, json, os, shutil, time
from pathlib import Path
BASE=Path('/mnt/ojc/workplace2/dh_scene_tau');ROOT=BASE/'fid'
STATE={'status':'starting','pid':os.getpid(),'started':time.time(),'active':{},'completed':[],'failed':[],'workers_per_gpu':2}
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save():
 p=ROOT/'logs/coordinator_parallel.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(STATE,heartbeat=time.time()),indent=2)+'\n');q.replace(p)
async def command(*args):
 p=await asyncio.create_subprocess_exec(*args,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
 out,err=await p.communicate();return p.returncode,out.decode().strip(),err.decode().strip()
def verify():
 s=json.load(open(ROOT/'audit/extraction_smoke.json'));assert s['status']=='passed'
 assert sha(ROOT/'code/extract.py')==s['identity']['worker_sha256']
 assert sha(ROOT/'audit/protocol.json')==s['identity']['protocol_sha256']
 return s['identity']
async def lane(gpu,reverse):
 task=f'lane_{gpu}_'+('back' if reverse else 'front');name='dh_scene_fid_'+task
 if reverse:await asyncio.sleep(8)
 while True:
  rc,out,err=await command('nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits');assert rc==0,err
  if int(out)>=12000:break
  STATE['active'][task]={'status':'waiting_for_12GB_free'};save();await asyncio.sleep(20)
 verify();assert shutil.disk_usage(ROOT).free>8*1024**3
 env=dict(os.environ,DH_GPUS=f'device={gpu}',SCENE_TAU_JOB_NAME=name)
 args=['bash',str(BASE/'run.sh'),'fid/code/extract_parallel.py','--shard',str(gpu),'--name',task]
 if reverse:args.append('--reverse')
 with (ROOT/'logs'/f'{task}.log').open('a') as log:
  proc=await asyncio.create_subprocess_exec(*args,cwd=BASE,env=env,stdout=log,stderr=asyncio.subprocess.STDOUT)
  STATE['active'][task]={'status':'running','container':name,'pid':proc.pid,'started':time.time()};save();rc=await proc.wait()
 STATE['active'].pop(task,None)
 if rc:STATE['failed'].append({'task':task,'returncode':rc})
 else:STATE['completed'].append(task)
 save()
async def heartbeat():
 while STATE['status']=='running':save();await asyncio.sleep(20)
async def main():
 guard=(ROOT/'logs/coordinator.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 identity=verify();STATE['status']='running';STATE['dispatcher_sha256']=sha(ROOT/'code/extract_parallel.py');save();beat=asyncio.create_task(heartbeat())
 results=await asyncio.gather(*(lane(g,r) for g in range(8) for r in (False,True)),return_exceptions=True)
 for i,r in enumerate(results):
  if isinstance(r,BaseException):STATE['failed'].append({'task_index':i,'error':repr(r)})
 if not STATE['failed']:
  groups=[json.loads(s) for s in (ROOT/'audit/groups.jsonl').read_text().splitlines()]
  for cid in range((len(groups)+31)//32):
   p=ROOT/'features'/f'chunk_{cid:05d}.npz';meta=json.load(open(p.with_suffix('.json')))
   assert meta['status']=='complete' and meta['identity']==identity
   assert meta['group_ids']==[g['group_id'] for g in groups[cid*32:(cid+1)*32]] and sha(p)==meta['npz_sha256']
  STATE['verified_unique_groups']=len(groups)
 STATE['status']='failed' if STATE['failed'] else 'features_complete';STATE['finished']=time.time();save();beat.cancel()
 print(json.dumps(STATE),flush=True)
 if STATE['failed']:raise RuntimeError(STATE['failed'])
if __name__=='__main__':asyncio.run(main())
