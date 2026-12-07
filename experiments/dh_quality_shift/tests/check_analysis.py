"""Synthetic algorithm checks; all generated data are in a deleted temporary directory."""
from pathlib import Path
import importlib.util,json,hashlib,tempfile,sys,contextlib,io,math
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
A=load('analyze_independent_fixture',ROOT/'code/analyze_shift.py')
V=load('verify_independent_fixture',ROOT/'code/verify_analysis.py')
checks=[]
with tempfile.TemporaryDirectory(prefix='dh_shift_analysis_check_') as temp:
 T=Path(temp);A.ROOT=T;V.ROOT=T
 for d in ['audit','code','manifests','reports/A']: (T/d).mkdir(parents=True,exist_ok=True)
 (T/'audit/statistical_plan.json').write_bytes((ROOT/'audit/statistical_plan.json').read_bytes())
 (T/'code/engine.py').write_text('# synthetic fixture engine\n');(T/'code/worker.py').write_text('# synthetic fixture worker\n')
 ident={'engine_sha256':A.sha(T/'code/engine.py'),'worker_sha256':A.sha(T/'code/worker.py'),'statistical_plan_sha256':A.sha(T/'audit/statistical_plan.json'),'history':0,'batch':1}
 (T/'audit/smoke.json').write_text(json.dumps({'numerical_identity':ident}))
 manifest=[]
 for split in ['val','test','train']:
  for si in range(2):
   for ei in range(2):
    key=f'A_{split}_{si}_{ei}'
    manifest.append(dict(key=key,experiment='A',scene=f'{split}_scene{si}',log_token=f'{split}_log{si}',split=split,exposure_token=key,camera='CAM_FRONT',edited=False,
                         versions={q:dict(input=f'/synthetic/{key}/{q}',input_sha256=f'i{key}{q}',gt=f'/synthetic/{key}/gt',gt_sha256=f'g{key}') for q in ['production','5k']}))
 path=T/'manifests/A_all.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in manifest));mh=A.sha(path)
 for r in manifest:
  for q,source in r['versions'].items():
   grid=A.COARSE if r['split']=='train' else sorted(A.COARSE+[275,300,325]);c=[]
   for tau in grid:
    vals={250:.2,350:.2008,275:.1996,300:.1997,325:.2000} if q=='production' else {250:.2008,350:.2,275:.2000,300:.1997,325:.1996}
    v=vals.get(tau,.5)
    c.append(dict(tau=tau,lpips=v,psnr=25-v,ssim=.9-v,dit_calls=1,actual_sigma=[tau/1000],actual_dit_time=[[tau/(1000+tau)]]))
   has_background=r['scene'].endswith('0')
   for candidate in c:
    for metric,value in [('lpips',.123),('psnr',23.),('ssim',.789)]:candidate['background_'+metric]=value if has_background else None
   job={k:r[k] for k in ['key','experiment','scene','log_token','split','exposure_token','camera','edited']}
   job.update(regions={'background_box':[0,0,128,128] if has_background else None,'asset_box':None},version=q,manifest_sha256=mh,identity_sha256=V.digest(ident),identity=ident,source=source,input_metrics=dict(lpips=.4 if q=='production' else .5,psnr=24 if q=='production' else 20,ssim=.8 if q=='production' else .7),candidates=c)
   for metric,value in [('lpips',.321),('psnr',21.),('ssim',.678)]:job['input_metrics']['background_'+metric]=value if has_background else None
   op=T/'runs/A'/r['split']/'rows'/f"{hashlib.sha256(r['key'].encode()).hexdigest()[:24]}_{q}.json";op.parent.mkdir(parents=True,exist_ok=True);op.write_text(json.dumps(job))
 def run(phase,grid='coarse',split=None):
  sys.argv=['analyze_shift.py','--experiment','A','--phase',phase,'--grid',grid,'--manifest',str(path)]
  if split:sys.argv+=['--split',split]
  with contextlib.redirect_stdout(io.StringIO()):A.main()
 run('develop');ref=json.loads((T/'audit/refinement_A.json').read_text());assert ref['additional_candidates']==[275,300,325];checks.append('development refinement grid')
 run('lock','fine');locked=json.loads((T/'audit/selection_A.json').read_text());assert (locked['a'],locked['b'],locked['c'])==(275,325,300);checks.append('fine development policy lock')
 for split,grid in [('test','fine'),('test','coarse'),('train','coarse'),('val','fine'),('val','coarse'),('all','coarse')]:run('report',grid,split)
 train=json.loads((T/'reports/A/train_coarse_report.json').read_text());assert train['locked_selection']['a']==250 and train['locked_selection']['b']==350 and train['final_development_selection']['a']==275;checks.append('coarse training report uses coarse policy despite fine final lock')
 for summary in sorted((T/'reports/A').glob('*.json')):
  V.verify_summary(summary)
 checks.append('independent verifier reconstructs all generated coarse/fine/development/test/train/pooled CSV and JSON')
 regional=json.loads((T/'reports/A/test_fine_report.json').read_text())['metric_coverage']
 assert all(r['n_scenes']==1 and r['n_exposures']==2 for r in regional if r['region']=='background')
 assert all(r['n_scenes']==0 and r['n_exposures']==0 for r in regional if r['region']=='asset')
 checks.append('missing local crops remain null; available-scene denominators and paired candidate support verified')
 # Corruption must be rejected, not accepted as a plausible report.
 broken=T/'reports/A/test_fine_report.json';original=broken.read_text();payload=json.loads(original);payload['fixed_strategy_effects']['gain_vs_joint']+=.01;broken.write_text(json.dumps(payload))
 try:V.verify_summary(broken)
 except AssertionError:checks.append('independent verifier rejects corrupted policy gain')
 else:raise AssertionError('corrupted gain passed verification')
 broken.write_text(original)
 # Missing a required fine candidate must fail before any summary can be accepted.
 record=next((T/'runs/A/test/rows').glob('*.json'));saved=record.read_text();j=json.loads(saved);j['candidates']=[r for r in j['candidates'] if r['tau']!=300];record.write_text(json.dumps(j));V.DATA_CACHE.clear()
 try:V.verify_summary(broken)
 except AssertionError:checks.append('independent verifier rejects missing fine candidate')
 else:raise AssertionError('missing fine candidate passed')
 record.write_text(saved)
 # Hierarchical weighting: two variants within one exposure are not two exposures.
 rows=[]
 for key,scene,exp,v in [('v1','s1','e1',1.),('v2','s1','e1',3.),('v3','s1','e2',6.),('v4','s2','e3',10.)]:
  rows.append(dict(key=key,split='val',scene=scene,log_token=scene,exposure_token=exp,version='production',tau=250,lpips=v,psnr=20.,ssim=.8))
 ex,sc=V.reduce_records(rows);assert len(ex)==3 and V.reduce_scenes(sc)[0]['lpips']==7.;checks.append('variant to exposure to equal-scene weighting')
 # Next50 has one version and must preserve independent/shared log grouping.
 external=[];external_jobs=[]
 for r in manifest:
  if r['split']!='val':continue
  new=dict(r);new['key']=r['key'].replace('A_','N_',1);new['experiment']='next50';new['split']='external';new['versions']={'production':r['versions']['production']}
  oldpath=T/'runs/A/val/rows'/f"{hashlib.sha256(r['key'].encode()).hexdigest()[:24]}_production.json"
  job=json.loads(oldpath.read_text());job.update(key=new['key'],experiment='next50',split='external');external.append(new);external_jobs.append(job)
 ep=T/'manifests/next50_all.jsonl';ep.write_text(''.join(json.dumps(r)+'\n' for r in external));eh=A.sha(ep)
 for job in external_jobs:
  job['manifest_sha256']=eh;op=T/'runs/next50/external/rows'/f"{hashlib.sha256(job['key'].encode()).hexdigest()[:24]}_production.json";op.parent.mkdir(parents=True,exist_ok=True);op.write_text(json.dumps(job))
 seen=[{'dataset':'next50','scene':f'val_scene{i}','log_token':f'val_log{i}','log_independent_of_main34':bool(i),'description':'synthetic scenario','observed_status':'synthetic known status'} for i in range(2)]
 (T/'audit/external_scene_seen.json').write_text(json.dumps({'scenes':seen}))
 sys.argv=['analyze_shift.py','--experiment','next50','--phase','next50','--manifest',str(ep)]
 with contextlib.redirect_stdout(io.StringIO()):A.main()
 V.verify_summary(T/'reports/next50/all_coarse_next50.json')
 checks.append('Next50 single-version opportunities and independent/shared-log grouping')
 evidence={'status':'passed','synthetic_only':True,'formal_metrics_generated':False,'checks':checks,'scalar_assertions':V.CHECKS['scalar_checks'],
           'analyzer_sha256':A.sha(ROOT/'code/analyze_shift.py'),'verifier_sha256':A.sha(ROOT/'code/verify_analysis.py'),'test_sha256':A.sha(__file__),
           'statistical_plan_sha256':A.sha(ROOT/'audit/statistical_plan.json')}
 (ROOT/'audit/analysis_unit_checks.json').write_text(json.dumps(evidence,indent=2)+'\n')
 print(json.dumps(evidence,indent=2))
