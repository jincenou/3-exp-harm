"""Verify complete frozen coverage and build the five-candidate analysis table."""
from pathlib import Path
from collections import Counter
import json,hashlib,math,os
ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 protocol=read(ROOT/'audit/protocol.json');psha=sha(ROOT/'audit/protocol.json')
 prep=read(ROOT/'audit/preparation.json')
 assert prep['protocol_sha256']==psha
 ledger=ROOT/'audit/source_records.jsonl'
 assert sha(ledger)==prep['source_records_sha256']
 out=ROOT/'tables/metrics.jsonl';temp=out.with_suffix('.tmp')
 counts=Counter();n=0;seen=set();input_counts=Counter();candidate_counts=Counter()
 expected_identity=None;expected_sigma=None;expected_time=None
 with temp.open('w') as stream:
  for line in ledger.open():
   ref=json.loads(line);key=(ref['experiment'],ref['key'],ref['version'])
   assert key not in seen;seen.add(key)
   op=Path(ref['source_record']);assert sha(op)==ref['source_record_sha256']
   old=read(op);assert old['identity_sha256']==protocol['old_identity_sha256']
   np=ROOT/'runs'/ref['experiment']/ref['split']/'rows'/op.name
   if not np.exists():raise RuntimeError('Incomplete tau400: '+str(np))
   new=read(np)
   assert new['content_sha256']==digest({k:v for k,v in new.items() if k!='content_sha256'})
   assert new['protocol_sha256']==psha
   assert new['source_record_sha256']==ref['source_record_sha256']
   assert new['source_record_path']==str(op)
   for field in ['key','experiment','scene','log_token','split','exposure_token','camera','version']:
    assert new[field]==old[field]==ref[field],(key,field)
   for field in ['source','regions','input_metrics']:
    assert new[field]==old[field],(key,field)
   assert new['source_identity']==old['identity']
   assert new['identity_sha256']==digest(new['identity'])
   if expected_identity is None:expected_identity=new['identity_sha256']
   assert new['identity_sha256']==expected_identity
   assert new['identity']['worker_sha256']==sha(ROOT/'code/worker.py')
   assert new['identity']['source_records_sha256']==prep['source_records_sha256']
   assert len(new['candidates'])==1 and new['candidates'][0]['tau']==400
   cand=new['candidates'][0]
   assert cand['dit_calls']==1 and cand['latent_shape']==[1,16,1,72,128]
   if expected_sigma is None:expected_sigma=cand['actual_sigma'];expected_time=cand['actual_dit_time']
   assert cand['actual_sigma']==expected_sigma and cand['actual_dit_time']==expected_time
   assert len(expected_sigma)==1 and abs(expected_sigma[0]-.4)<.001
   if cand.get('image_path'):assert sha(cand['image_path'])==cand['image_sha256']
   previous={c['tau']:c for c in old['candidates']}
   for tau in protocol['grid']:
    c=cand if tau==400 else previous[tau]
    result={k:ref.get(k) for k in ['key','experiment','scene','log_token','split','exposure_token','camera','version','edited','b_visible_exposure','log_independent_of_main34','input_sha256','gt_sha256']}
    result.update(tau=tau,source_record=str(np if tau==400 else op),
     source_record_sha256=sha(np) if tau==400 else ref['source_record_sha256'],
     prediction_rgb_sha256=c['prediction_rgb_sha256'])
    if ref['experiment']=='B':result['visibility_class']='both_visible'
    for prefix in ['', 'asset_', 'background_']:
     for metric in ['lpips','psnr','ssim']:
      field=prefix+metric;v=c[field]
      assert v is None or (type(v) in (float,int) and math.isfinite(v)),(key,tau,field)
      if not prefix:assert v is not None
      result[field]=v
    for m in ['lpips','psnr','ssim']:result['input_'+m]=old['input_metrics'][m]
    stream.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')
    counts[ref['experiment']]+=1;candidate_counts[str(tau)]+=1;n+=1
   input_counts[ref['experiment']]+=1
 assert len(seen)==protocol['expected_new_predictions']==48700
 assert candidate_counts==Counter({str(t):48700 for t in protocol['grid']})
 assert n==243500
 temp.replace(out)
 receipt=dict(status='passed',rows=n,version_records=len(seen),by_experiment=dict(counts),
  input_version_counts=dict(input_counts),by_tau=dict(candidate_counts),new_identity_sha256=expected_identity,
  actual_sigma400=expected_sigma,actual_dit_time400=expected_time,table_sha256=sha(out),
  protocol_sha256=psha,source_records_sha256=prep['source_records_sha256'],
  assembly_script_sha256=sha(__file__),source_reuse='194800 exact old metric records, unmodified',
  source_image_validation='New worker rehashed every input and GT before inference; unchanged cached source hash must match frozen ledger.')
 (ROOT/'audit/table_verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(receipt,ensure_ascii=False),flush=True)
if __name__=='__main__':main()

