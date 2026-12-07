"""Alternative chunk dispatcher using the unchanged, smoke-tested extractor."""
import argparse,fcntl,json,os,time
from pathlib import Path
import numpy as np
import torch
import extract as ex
ROOT=ex.ROOT

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--shard',type=int,required=True);ap.add_argument('--shards',type=int,default=8)
 ap.add_argument('--reverse',action='store_true');ap.add_argument('--max-new-chunks',type=int)
 ap.add_argument('--name',required=True);a=ap.parse_args()
 assert 0<=a.shard<a.shards and a.name.replace('_','').isalnum()
 protocol=json.load(open(ROOT/'audit/protocol.json'));smoke=json.load(open(ROOT/'audit/extraction_smoke.json'))
 identity=smoke['identity']
 assert smoke['status']=='passed' and identity['worker_sha256']==ex.sha(ex.__file__) and identity['protocol_sha256']==ex.sha(ROOT/'audit/protocol.json')
 assert ex.engine.digest(ex.engine.numerical_identity())==identity['diffusion_identity']
 ex.frozen_worker.verify_weights(ROOT/'state',ex.engine.numerical_identity()['weights_sha256'])
 for label in ['groups','reuse']:
  ref=protocol['sources'][label];assert ex.sha(ref['path'])==ref['sha256']
 groups=[json.loads(x) for x in (ROOT/'audit/groups.jsonl').read_text().splitlines()]
 reuse=json.load(open(ROOT/'audit/reuse.json'))
 chunks=[i for i in range((len(groups)+ex.CHUNK-1)//ex.CHUNK) if i%a.shards==a.shard]
 if a.reverse:chunks.reverse()
 model=None;started=time.monotonic();completed=0;new_chunks=0;skipped=0
 with torch.inference_mode():
  for cid in chunks:
   selected=groups[cid*ex.CHUNK:(cid+1)*ex.CHUNK]
   npz=ROOT/'features'/f'chunk_{cid:05d}.npz';meta=npz.with_suffix('.json')
   lock=npz.with_suffix('.lock').open('a')
   try:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
     skipped+=1;continue
    if meta.exists():
     old=json.load(open(meta));assert old['identity']==identity and old['group_ids']==[j['group_id'] for j in selected]
     assert ex.sha(npz)==old['npz_sha256'];continue
    if model is None:model=ex.Extractor(protocol,reuse)
    begin=time.monotonic();features,records=model.chunk(selected)
    tmp=npz.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez(tmp,features=features,group_ids=np.array([j['group_id'] for j in selected]));tmp.replace(npz)
    ex.save(meta,{'status':'complete','identity':identity,'dispatcher_sha256':ex.sha(__file__),'chunk_id':cid,
                 'group_ids':[j['group_id'] for j in selected],'npz_sha256':ex.sha(npz),'shape':list(features.shape),'records':records})
    completed+=len(selected);new_chunks+=1
    event={'status':'running','name':a.name,'chunk':cid,'chunk_groups':len(selected),'chunk_seconds':time.monotonic()-begin,
           'completed_new_groups':completed,'seconds':time.monotonic()-started,'stats':model.stats}
    ex.save(ROOT/'logs'/f'{a.name}_status.json',event);print(json.dumps(event),flush=True)
    if a.max_new_chunks and new_chunks>=a.max_new_chunks:break
   finally:lock.close()
 event={'status':'complete','name':a.name,'completed_new_groups':completed,'new_chunks':new_chunks,'busy_chunks_skipped':skipped,
        'seconds':time.monotonic()-started,'stats':model.stats if model else {}}
 ex.save(ROOT/'logs'/f'{a.name}_status.json',event);print(json.dumps(event),flush=True)

if __name__=='__main__':main()
