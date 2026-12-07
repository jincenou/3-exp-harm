"""Freeze this exploratory extension before new tau=400 results exist."""
from pathlib import Path
import json,hashlib,datetime,statistics
ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau')
OLD=ROOT.parent/'dh_quality_shift'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def main():
 for name in ['audit','runs','logs','tables','reports','cache/tmp','cache/huggingface','cache/mpl']:
  (ROOT/name).mkdir(parents=True,exist_ok=True)
 link=ROOT/'checkpoints'
 if not link.exists():link.symlink_to(ROOT.parent/'dh_tau/checkpoints',target_is_directory=True)
 audit=json.loads((ROOT/'audit/data_design_review.json').read_text())
 assert audit['status']=='passed' and not audit['metadata_validation_errors']
 protocol=dict(schema_version=1,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  status='locked_before_new400',objective='Different scene descriptions: candidate time preferences, practical swap cost, and leave-one-log-out type selection.',
  grid=[100,175,250,350,400],reused_grid=[100,175,250,350],new_grid=[400],
  sources=audit['sources'],official_scene_source=audit['official_scene_source'],tag_rules=audit['rules'],
  history=0,batch=1,training=False,dit_calls_per_prediction=1,
  base_model='/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl',
  base_model_sha256='6e65e9ec33019a49f7f0d15f81f5e089c2527e131bd5339d6a14f9b3531db524',
  old_identity_sha256='28f9216afecb0853f7a5960f1fec12a0bfd6fbffe05716376ca5d60ddeafe4b3',
  expected_new_predictions=48700,expected_reused_candidates=194800,
  main_metric='FP32 VGG LPIPS, untruncated; other metrics PSNR and SSIM',
  preprocessing='PIL RGB LANCZOS 1024x576, [-1,1]; BF16 inference',
  aggregation='variant mean per physical exposure, exposure mean per scene, equal scenes per type',
  selection_tie_break=['lowest LPIPS','nearest 250','lower tau'],
  near_optimal_absolute_lpips=0.001,
  near_optimal_role='descriptive tolerance only, not practical-benefit threshold',
  cv=dict(unit='entire acquisition log',scope='separate experiment and version',
   global_selection='minimum scene-equal LPIPS over all other logs',
   type_selection='minimum scene-equal LPIPS over same-tag scenes in other logs',
   minimum_other_type_logs=2,unsupported='report separately; global fallback is not type-specialist success',
   evaluation='same held-out type scenes for 250, selected global, selected type',
   leakage='No held-out log frames, cameras, variants, other versions, or related A/B/Next50 views used for selection'),
  sensitivities=['rain excluding night mention','A on B-visible exposures','Next50 edited/un-edited','Next50 main-log-independent subset'],
  interpretation=['Exploratory follow-up: old candidates and scenes already inspected.',
    'Tags are overlapping description keywords, not exhaustive frame-level labels.',
    'One night/rain log cannot establish night generalization or separate night/rain causes.',
    '400 is a candidate interval boundary, not proof of continuous optimum or no benefit above400.',
    'Type-conditioned OOF assumes known tag; not a trained image-only selector.',
    'Old500/750 only contextual boundary evidence, excluded from new primary selection.'],
  research_sources=['https://arxiv.org/html/2602.24096v1',
    'https://github.com/NVIDIA/harmonizer',
    'https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md'])
 p=ROOT/'audit/protocol.json'
 if p.exists():
  previous=json.loads(p.read_text());protocol['created_utc']=previous['created_utc']
  assert previous==protocol,'Existing protocol differs; do not overwrite'
 else:save(p,protocol)
 ledger=ROOT/'audit/source_records.jsonl'
 all_rows={};counts={};key_mapping={}
 with ledger.open('w') as target:
  for exp,s in audit['sources'].items():
   mp=Path(s['path']);assert sha(mp)==s['sha256']
   rows=[json.loads(x) for x in mp.read_text().splitlines()]
   all_rows[exp]=rows;counts[exp]=0
   for row in rows:
    key_mapping[row['key']]=row
    stem=hashlib.sha256(row['key'].encode()).hexdigest()[:24]
    for q in row['versions']:
     old=OLD/'runs'/exp/row['split']/'rows'/f'{stem}_{q}.json'
     rec=json.loads(old.read_text())
     assert rec['identity_sha256']==protocol['old_identity_sha256']
     assert {100,175,250,350}<=set(c['tau'] for c in rec['candidates'])
     item=dict(key=row['key'],experiment=exp,scene=row['scene'],log_token=row['log_token'],
      split=row['split'],exposure_token=row['exposure_token'],camera=row['camera'],version=q,
      edited=bool(row.get('edited',False)),b_visible_exposure=row.get('b_visible_exposure',False),
      log_independent_of_main34=row.get('log_independent_of_main34'),
      source_record=str(old),source_record_sha256=sha(old),manifest_sha256=s['sha256'],
      input_sha256=rec['source']['input_sha256'],gt_sha256=rec['source']['gt_sha256'])
     target.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
     counts[exp]+=1
 # Select illustrative cases by original input score, before looking at new400.
 selections=[]
 for exp,scene in [('B','scene-0637'),('B','scene-1081'),('next50','scene-0043'),('next50','scene-0060')]:
  rows=[r for r in all_rows[exp] if r['scene']==scene]
  scored=[]
  for row in rows:
   stem=hashlib.sha256(row['key'].encode()).hexdigest()[:24]
   rec=json.loads((OLD/'runs'/exp/row['split']/'rows'/f'{stem}_production.json').read_text())
   scored.append((rec['input_metrics']['lpips'],row['key']))
  mid=statistics.median(v for v,k in scored);_,key=min(scored,key=lambda a:(abs(a[0]-mid),a[1]))
  selections.append(dict(key=key,experiment=exp,scene=scene,rule='production input LPIPS nearest scene median'))
  if exp=='B':
   akey=key_mapping[key]['a_key'];assert akey in key_mapping
   selections.append(dict(key=akey,experiment='A',scene=scene,rule='same exposure as selected visible B'))
 keys=sorted({x['key'] for x in selections})
 save(ROOT/'audit/visual_keys.json',dict(keys=keys,selections=selections,selection_used_tau400=False))
 save(ROOT/'audit/preparation.json',dict(status='passed',protocol_sha256=sha(p),source_records_sha256=sha(ledger),
  source_record_count=sum(counts.values()),counts=counts,visual_keys=len(keys),created_utc=protocol['created_utc']))
 print(json.dumps(dict(status='passed',version_records=sum(counts.values()),visual_keys=len(keys)),ensure_ascii=False))
if __name__=='__main__':main()

