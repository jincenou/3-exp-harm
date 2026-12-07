import sys, json, time, hashlib
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
import engine

ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau')
GRID=[100,175,250,350,400]
runner=engine.Runner()
assert not runner.model.vae_skip_connection
metric=FeatureExtractorInceptionV3('inception-v3-compat',['2048'],feature_extractor_weights_path='/mnt/ojc/workplace2/dh_tau/cache/fid/weights-inception-2015-12-05-6726825d.pth',feature_extractor_internal_dtype='float32').cuda().eval().requires_grad_(False)
checks=[];images=[];times=[]
original=runner.model.vae_encode
with torch.inference_mode():
 for entry in json.load(open(ROOT/'fid/audit/smoke_rows.json')):
  new=json.load(open(entry['source_record']));old=json.load(open(new['source_record_path']))
  source=engine.load_image(old['source']['input'])[None,:,None].cuda().to(torch.bfloat16)
  expected={c['tau']:c['prediction_rgb_sha256'] for c in old['candidates']};expected[400]=new['candidates'][0]['prediction_rgb_sha256']
  with torch.autocast('cuda',dtype=torch.bfloat16): latent=original(source)
  def cached(x):
   assert x is source
   return latent
  runner.model.vae_encode=cached
  for tau in GRID:
   pred,event=runner.predict(source,tau);rgb=engine.rgb_bytes(pred)
   got=hashlib.sha256(rgb.tobytes()).hexdigest()
   assert got==expected[tau],(entry['key'],tau,got,expected[tau])
   images.append(rgb);times.append(event['seconds'])
   checks.append({'key':entry['key'],'version':entry['version'],'tau':tau,'rgb_sha256':got,'seconds':event['seconds']})
  runner.model.vae_encode=original
  pred,event=runner.predict(source,250);rgb=engine.rgb_bytes(pred)
  assert hashlib.sha256(rgb.tobytes()).hexdigest()==expected[250]
  print(json.dumps({'source':entry['experiment'],'cached_mean_s':sum(times[-5:])/5,'full_forward_s':event['seconds']}),flush=True)
 # Check feature precision with the same image in different batch sizes.
 old_tf32=torch.backends.cuda.matmul.allow_tf32
 torch.backends.cuda.matmul.allow_tf32=False
 with torch.backends.cudnn.flags(benchmark=False,deterministic=True,allow_tf32=False),torch.autocast('cuda',enabled=False):
  a=torch.from_numpy(np.stack(images)).permute(0,3,1,2).cuda()
  many=metric(a)[0];one=torch.cat([metric(a[i:i+1])[0] for i in range(len(a))])
  diff=float((many-one).abs().max());assert diff<1e-4,diff
 torch.backends.cuda.matmul.allow_tf32=old_tf32
out={'status':'passed','checks':checks,'vae_cache':'Exact per-image encoded latent shared across five time conditions; all output RGB hashes match frozen records','feature_batch_max_difference':diff,'mean_cached_prediction_seconds':sum(times)/len(times)}
(ROOT/'fid/audit/replay_smoke.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='checks'}),flush=True)
