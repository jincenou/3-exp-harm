"""Resumable FID features with byte-exact replay of sparse-retention predictions."""
import argparse, contextlib, fcntl, hashlib, importlib.metadata, io, json, math, os, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
import engine
import worker as frozen_worker

BASE=Path('/mnt/ojc/workplace2/dh_scene_tau')
ROOT=BASE/'fid'
GRID=[100,175,250,350,400]
VARIANTS=['gt','input']+[str(t) for t in GRID]
CHUNK=32

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,j):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
 q.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def digest(j):return hashlib.sha256(json.dumps(j,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

class Extractor:
 def __init__(self,protocol,reuse,smoke=False):
  self.protocol=protocol;self.reuse=reuse['index'];self.matrices={};self.matrix_meta={x['npz']:x for x in reuse['matrices']}
  self.metric=FeatureExtractorInceptionV3('inception-v3-compat',['2048'],feature_extractor_weights_path=protocol['weights_path'],feature_extractor_internal_dtype='float32').cuda().eval().requires_grad_(False)
  self.runner=None;self.cache_sha={};self.stats=dict(replayed=0,saved_png=0,reused_feature=0,new_features=0)
  self.pending=[];self.force_replay=smoke

 def metric_batch(self,images):
  tf32=torch.backends.cuda.matmul.allow_tf32
  torch.backends.cuda.matmul.allow_tf32=False
  try:
   with torch.backends.cudnn.flags(benchmark=False,deterministic=True,allow_tf32=False),torch.autocast('cuda',enabled=False):
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).cuda()
    y=self.metric(x)[0]
    assert y.dtype==torch.float32 and y.shape==(len(images),2048) and torch.isfinite(y).all()
    return y.cpu().numpy()
  finally:torch.backends.cuda.matmul.allow_tf32=tf32

 def old_feature(self,key):
  if key not in self.reuse:return None
  ref=self.reuse[key];p=ref['npz']
  if p not in self.matrices:
   meta=self.matrix_meta[p]
   assert sha(p)==meta['npz_sha256'] and sha(meta['meta'])==meta['meta_sha256']
   with np.load(p,allow_pickle=False) as z:self.matrices[p]=z['features'].copy()
   assert self.matrices[p].dtype==np.float32 and self.matrices[p].shape[1]==2048
  return self.matrices[p][ref['index']]

 def source_bytes(self,p,expected):
  content=Path(p).read_bytes();assert hashlib.sha256(content).hexdigest()==expected,p
  return content

 def pixels(self,content,raw=True):
  with Image.open(io.BytesIO(content)) as im:
   if raw:im=im.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS)
   else:assert im.mode=='RGB' and im.size==(1024,576)
   return np.array(im,dtype=np.uint8,copy=True)

 def flush(self,features):
  if not self.pending:return
  values=self.metric_batch([x[2] for x in self.pending])
  for (i,v,_),value in zip(self.pending,values):features[i,v]=value
  self.stats['new_features']+=len(self.pending);self.pending=[]

 def store(self,features,i,v,pixels):
  self.pending.append((i,v,pixels))
  if len(self.pending)==32:self.flush(features)

 def check_reuse(self):
  selected=[]
  for prefix in ['raw:','rgb:']:
   selected.extend([k for k in self.reuse if k.startswith(prefix)][:4])
  errors=[]
  for key in selected:
   ref=self.reuse[key];content=self.source_bytes(ref['source_image'],ref['source_file_sha256'])
   rgb=self.pixels(content,raw=key.startswith('raw:'))
   if key.startswith('rgb:'):assert hashlib.sha256(rgb.tobytes()).hexdigest()==key[4:]
   actual=self.metric_batch([rgb])[0];expected=self.old_feature(key)
   error=float(np.max(np.abs(actual-expected)));assert error<1e-4,(key,error)
   errors.append(error)
  return {'count':len(errors),'max_error':max(errors,default=0)}

 def chunk(self,groups):
  features=np.full((len(groups),7,2048),np.nan,dtype=np.float32)
  records=[]
  for i,j in enumerate(groups):
   start=time.monotonic();record={'group_id':j['group_id'],'index':j['index'],'methods':{}}
   raw_input=None
   for v,role in enumerate(['gt','input']):
    content=self.source_bytes(j['source'][role],j[role+'_sha256'])
    if role=='input':raw_input=self.pixels(content)
    cached=self.old_feature('raw:'+j[role+'_sha256'])
    if cached is not None:
     features[i,v]=cached;self.stats['reused_feature']+=1;record['methods'][role]='content_exact_feature_cache'
    else:
     self.store(features,i,v,raw_input if role=='input' else self.pixels(content));record['methods'][role]='new_inception'
   source=None;latent=None;original=None
   try:
    for v,t in enumerate(GRID,start=2):
     c=j['predictions'][str(t)];expected=c['prediction_rgb_sha256'];cached=self.old_feature('rgb:'+expected)
     if cached is not None and not self.force_replay:
      features[i,v]=cached;self.stats['reused_feature']+=1;record['methods'][str(t)]='content_exact_feature_cache';continue
     if c.get('image_path') and not self.force_replay:
      rgb=self.pixels(self.source_bytes(c['image_path'],c['image_sha256']),raw=False)
      self.stats['saved_png']+=1;method='saved_png'
     else:
      if self.runner is None:
       self.runner=engine.Runner();del self.runner.perceptual
       assert not self.runner.model.vae_skip_connection
      if source is None:
       source=(torch.from_numpy(raw_input.astype(np.float32)).permute(2,0,1)/127.5-1)[None,:,None].cuda().to(torch.bfloat16)
       original=self.runner.model.vae_encode
       with torch.autocast('cuda',dtype=torch.bfloat16):latent=original(source)
       def cached_encode(x):
        assert x is source
        return latent
       self.runner.model.vae_encode=cached_encode
      pred,event=self.runner.predict(source,t);rgb=engine.rgb_bytes(pred);del pred
      assert event['dit_calls']==1 and event['latent_shape']==[1,16,1,72,128]
      record.setdefault('replay_events',{})[str(t)]=event
      self.stats['replayed']+=1;method='hash_verified_replay_cached_input_latent'
     got=hashlib.sha256(rgb.tobytes()).hexdigest()
     assert got==expected,(j['key'],j['version'],t,got,expected)
     record['methods'][str(t)]=method
     self.store(features,i,v,rgb)
   finally:
    if original is not None:self.runner.model.vae_encode=original
    del source,latent
   record['seconds']=time.monotonic()-start;records.append(record)
  self.flush(features)
  assert np.isfinite(features).all()
  return features,records

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=8)
 ap.add_argument('--smoke',action='store_true');ap.add_argument('--limit-groups',type=int,default=4)
 a=ap.parse_args();assert 0<=a.worker<a.workers
 p=ROOT/'audit/protocol.json';protocol=json.load(open(p));assert protocol['status']=='locked'
 assert importlib.metadata.version('torch-fidelity')=='0.4.0' and importlib.metadata.version('Pillow')=='11.1.0'
 for name in ['groups','reuse']:
  ref=protocol['sources'][name];assert sha(ref['path'])==ref['sha256']
 assert sha(protocol['weights_path'])==protocol['weights_sha256']
 # No change to the diffusion engine/wrapper/weights used for the existing scores.
 expected=json.load(open(BASE/'audit/protocol.json'))['old_identity_sha256']
 assert engine.digest(engine.numerical_identity())==expected
 frozen_worker.verify_weights(ROOT/'state',engine.numerical_identity()['weights_sha256'])
 groups=[json.loads(x) for x in (ROOT/'audit/groups.jsonl').read_text().splitlines()]
 reuse=json.load(open(ROOT/'audit/reuse.json'))
 identity={'protocol_sha256':sha(p),'worker_sha256':sha(__file__),'variants':VARIANTS,'dtype':'float32','feature_dim':2048,'chunk_size':CHUNK,'diffusion_identity':expected}
 if not a.smoke:
  check=json.load(open(ROOT/'audit/extraction_smoke.json'));assert check['status']=='passed' and check['identity']==identity
 folder=ROOT/('smoke' if a.smoke else 'features');folder.mkdir(exist_ok=True)
 model=Extractor(protocol,reuse,smoke=a.smoke);started=time.monotonic()
 if a.smoke:
  reuse_check=model.check_reuse()
  with torch.inference_mode():features,records=model.chunk(groups[:a.limit_groups])
  save(ROOT/'audit/extraction_smoke.json',{'status':'passed','identity':identity,'replay_groups':len(records),'replay_predictions':model.stats['replayed'],'reuse_check':reuse_check,'feature_shape':list(features.shape),'statistics':model.stats,'seconds':time.monotonic()-started})
  print(json.dumps({'status':'smoke_passed','statistics':model.stats,'reuse_check':reuse_check}),flush=True);return
 done=0
 with torch.inference_mode():
  for chunk_id,start in enumerate(range(0,len(groups),CHUNK)):
   if chunk_id%a.workers!=a.worker:continue
   selected=groups[start:start+CHUNK];npz=folder/f'chunk_{chunk_id:05d}.npz';meta=npz.with_suffix('.json')
   lock=npz.with_suffix('.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   try:
    if meta.exists():
     receipt=json.load(open(meta));assert receipt['identity']==identity and receipt['group_ids']==[j['group_id'] for j in selected]
     assert sha(npz)==receipt['npz_sha256'];done+=len(selected);continue
    feat,records=model.chunk(selected)
    temp=npz.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez(temp,features=feat,group_ids=np.array([j['group_id'] for j in selected]));temp.replace(npz)
    save(meta,{'status':'complete','identity':identity,'chunk_id':chunk_id,'group_ids':[j['group_id'] for j in selected],'npz_sha256':sha(npz),'shape':list(feat.shape),'records':records})
    done+=len(selected)
    event={'status':'running','worker':a.worker,'completed_groups':done,'chunk':chunk_id,'seconds':time.monotonic()-started,'stats':model.stats}
    save(ROOT/'logs'/f'worker_{a.worker:02d}_status.json',event);print(json.dumps(event),flush=True)
   finally:lock.close()
 save(ROOT/'logs'/f'worker_{a.worker:02d}_status.json',{'status':'complete','worker':a.worker,'completed_groups':done,'seconds':time.monotonic()-started,'stats':model.stats})
 print(json.dumps({'status':'complete','worker':a.worker,'completed_groups':done,'seconds':time.monotonic()-started,'stats':model.stats}),flush=True)

if __name__=='__main__':main()
