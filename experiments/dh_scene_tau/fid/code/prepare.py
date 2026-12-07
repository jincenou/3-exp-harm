"""Freeze FID addendum sources and content-addressed reuse before measuring FID."""
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json
from PIL import Image

ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau')
OUT=ROOT/'fid'
OLD=Path('/mnt/ojc/workplace2/dh_tau')
GRID=[100,175,250,350,400]

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,j):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
 assert not (OUT/'audit/protocol.json').exists(),'Prepared protocol is immutable; reuse rather than overwrite.'
 report=json.load(open(ROOT/'reports/summary.json'))
 verification=json.load(open(ROOT/'audit/table_verification.json'))
 assert sha(ROOT/'tables/metrics.jsonl')==verification['table_sha256']
 jobs={}; exposure_scores=defaultdict(lambda:defaultdict(list))
 for line in (ROOT/'tables/metrics.jsonl').open():
  r=json.loads(line);jk=(r['experiment'],r['key'],r['version'])
  if jk not in jobs:
   jobs[jk]={k:r[k] for k in ('experiment','key','version','scene','log_token','split','camera','exposure_token','edited','b_visible_exposure','log_independent_of_main34','input_sha256','gt_sha256')}
   jobs[jk]['predictions']={}
  jobs[jk]['predictions'][str(r['tau'])]={k:r[k] for k in ('prediction_rgb_sha256','source_record','source_record_sha256')}
  exposure_scores[(r['experiment'],r['version'],r['exposure_token'])][r['tau']].append(r['lpips'])
 assert len(jobs)==48700
 oracle={k:min(GRID,key=lambda t:(sum(v[t])/len(v[t]),abs(t-250),t)) for k,v in exposure_scores.items()}
 def prepare(j):
  assert sorted(map(int,j['predictions']))==GRID
  for t in [100,400]:
   c=j['predictions'][str(t)];p=Path(c['source_record'])
   assert sha(p)==c['source_record_sha256'],p
   record=json.load(open(p))
   assert all(record[k]==j[k] for k in ('key','version','experiment','scene','camera','exposure_token'))
   if t==100:j['source']=record['source']
   assert record['source']==j['source']
   for candidate in record['candidates']:
    tau=str(candidate['tau'])
    if tau not in j['predictions']:continue
    assert candidate['prediction_rgb_sha256']==j['predictions'][tau]['prediction_rgb_sha256']
    if candidate.get('image_path'):
     j['predictions'][tau]['image_path']=candidate['image_path']
     j['predictions'][tau]['image_sha256']=candidate['image_sha256']
  assert all(j['source'][x]==j[x] for x in ('input_sha256','gt_sha256'))
  j['lpips_exposure_oracle_tau']=oracle[(j['experiment'],j['version'],j['exposure_token'])]
  return j
 with ThreadPoolExecutor(max_workers=8) as pool: prepared=list(pool.map(prepare,jobs.values()))
 # The calculation retains every paired record; exact duplicate pixels only share computation.
 groups={};aliases=[]
 for j in prepared:
  key=j['input_sha256']+'_'+j['gt_sha256']
  if key in groups:
   proto=groups[key]
   assert all(proto['predictions'][str(t)]['prediction_rgb_sha256']==j['predictions'][str(t)]['prediction_rgb_sha256'] for t in GRID)
  else:groups[key]={**j,'group_id':key}
  aliases.append({k:j[k] for k in j if k not in ('source','predictions')}|{'group_id':key})
 order={'next50':0,'B':1,'A':2}
 groups=sorted(groups.values(),key=lambda j:(order[j['experiment']],j['group_id']))
 for index,j in enumerate(groups):j['index']=index
 wanted_rgb={p['prediction_rgb_sha256'] for j in groups for p in j['predictions'].values()}
 wanted_raw={j[r+'_sha256'] for j in groups for r in ['input','gt']}
 reuse={}; matrices=[]; pending=[]
 old_protocol=json.load(open(OLD/'audit/fid/protocol.json'))
 for split in ('val','test'):
  for variant in ['gt','input']+[f'tau_{t}' for t in GRID[:-1]]:
   meta_path=OLD/'runs/fid/features'/split/(variant+'.json');meta=json.load(open(meta_path));npz=meta_path.with_suffix('.npz')
   assert meta['status']=='complete' and sha(npz)==meta['npz_sha256']
   assert meta['identity']['protocol_sha256']==sha(OLD/'audit/fid/protocol.json')
   matrices.append({'npz':str(npz),'npz_sha256':meta['npz_sha256'],'meta':str(meta_path),'meta_sha256':sha(meta_path)})
   for i,s in enumerate(meta['sources']):
    ref={'npz':str(npz),'index':i,'source_image':s['image_path'],'source_file_sha256':s['image_sha256']}
    if variant in ['gt','input']:
     if s['image_sha256'] in wanted_raw:reuse.setdefault('raw:'+s['image_sha256'],ref)
    else:pending.append((s,ref))
 def inspect_old(pair):
  s,ref=pair
  assert sha(s['image_path'])==s['image_sha256']
  with Image.open(s['image_path']) as im:
   assert im.mode=='RGB' and im.size==(1024,576)
   h=hashlib.sha256(im.tobytes()).hexdigest()
  return ('rgb:'+h,ref) if h in wanted_rgb else None
 with ThreadPoolExecutor(max_workers=8) as pool:
  for result in pool.map(inspect_old,pending):
   if result:reuse.setdefault(*result)
 for name,rows in [('groups',groups),('aliases',aliases)]:
  with (OUT/'audit'/f'{name}.jsonl').open('w') as f:
   for j in rows:f.write(json.dumps(j,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
 save(OUT/'audit/reuse.json',{'matrices':matrices,'index':reuse})
 scene_metadata={s['scene']:{k:s[k] for k in ('scene','log_token','description','tags','splits')} for s in report['per_scene']}
 save(OUT/'audit/scenes.json',scene_metadata)
 counts={'paired_records':len(aliases),'unique_input_gt_groups':len(groups),'predictions_represented':len(aliases)*5,
         'unique_predictions_to_extract':len(groups)*5,'reused_output_features':sum('rgb:'+p['prediction_rgb_sha256'] in reuse for j in groups for p in j['predictions'].values()),
         'reused_raw_features':sum('raw:'+j[r+'_sha256'] in reuse for j in groups for r in ['input','gt']),
         'saved_png_candidates':sum('image_path' in p for j in groups for p in j['predictions'].values())}
 protocol={'status':'locked','created_utc':datetime.now(timezone.utc).isoformat(),'grid':GRID,'variants':['gt','input']+[str(t) for t in GRID],
 'purpose':'Post hoc full-data FID addendum to scene-type timestep experiment; no training; old LPIPS results unchanged',
 'sources':{name:{'path':str(path),'sha256':sha(path)} for name,path in {'main_protocol':ROOT/'audit/protocol.json','main_table':ROOT/'tables/metrics.jsonl','main_summary':ROOT/'reports/summary.json','groups':OUT/'audit/groups.jsonl','aliases':OUT/'audit/aliases.jsonl','reuse':OUT/'audit/reuse.json','scene_metadata':OUT/'audit/scenes.json'}.items()},
 'counts':counts,'weights_path':old_protocol['weights_path'],'weights_sha256':old_protocol['weights_sha256'],
 'feature_library':'torch-fidelity','feature_library_version':'0.4.0','feature_extractor':'inception-v3-compat','feature_dim':2048,
 'image_preprocessing':'Pillow11.1.0 RGB LANCZOS1024x576 for input/GT; prediction round/clamp uint8 exactly matching stored RGB SHA; no crop/augmentation/JPEG',
 'inception_preprocessing':'uint8 direct; internal TF-compatible bilinear299x299 and (x-128)/128',
 'feature_precision':'FP32; autocast and TF32 off; deterministic cuDNN; batch32 and retained last batch',
 'diffusion':'Frozen original BF16 model; history0; batch1; one DiT per output; input VAE encoding may be cached across taus only if every output RGB hash matches original record',
 'reuse':'Only content-exact images/previous FP32 feature caches under the same Inception protocol; verify hashes and source lineage',
 'aggregation':'Standard pooled FID over paired manifest records; repeated edit variants and corresponding GT keep the same weights; no averaging feature vectors across variants or per-scene FIDs',
 'statistics':'float64 mean and unbiased sample covariance ddof1; stable PSD symmetric formulation or cross-Gram equivalent, checked against torch-fidelity standard within1e-3; no ridge/epsilon',
 'selection':'Exploratory leave-one-acquisition-log-out, separate experiment/version. Select FID-global from all other logs; FID-type from same-tag other logs with >=2 donor logs; nearest250 then smaller tau tie. Score corresponding heldout images against GT; eligible-only type comparison plus explicit fallback. Also evaluate already-frozen LPIPS log policies and LPIPS exposure-oracle output collection (not a FID oracle).',
 'reports':['full pooled five-point curves and input baseline','official scene-description types and per-scene curves with n','production/5k minima shifts and cross-use penalty','out-of-log FID-global versus FID-type and original LPIPS-type policy','rain excluding night','A on B-visible exposures','Next50 edited/un-edited and main-log-independent sensitivity'],
 'limitations':['All existing splits used exploratorily; not untouched external confirmation','FID is distributional, not per-frame additive or an image fidelity guarantee','Small scene/type samples and correlated frames; report n and logs, no IID confidence claim','One night log cannot establish night generalization','Different pooling from scene-equal LPIPS; compare policies within the same FID population','400 is the candidate upper boundary'],
 'research_sources':['https://github.com/toshas/torch-fidelity/tree/v0.4.0','https://arxiv.org/abs/1911.07023']}
 save(OUT/'audit/protocol.json',protocol)
 print(json.dumps(counts),flush=True)

if __name__=='__main__':main()
