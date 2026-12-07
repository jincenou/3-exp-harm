"""Independent pooled-feature recomputation and original LPIPS-policy reconciliation."""
import argparse,json,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from torch_fidelity.metric_fid import fid_statistics_to_metric
from threadpoolctl import threadpool_limits
import fidmath as fm
ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau/fid');BASE=ROOT.parent
GRID=[100,175,250,350,400];VARS=['gt','input']+[str(t) for t in GRID]
LIMIT=threadpool_limits(limits=2)

def official_fid(out,gt):
 def stats(x):
  x=np.asarray(x,dtype=np.float64)
  return {'mu':np.mean(x,axis=0),'sigma':np.cov(x,rowvar=False,ddof=1)}
 return float(fid_statistics_to_metric(stats(out),stats(gt),verbose=False)['frechet_inception_distance'])

def belongs(tags,category):
 if category=='all':return True
 if category=='night_rain':return set(['night','rain']).issubset(tags)
 if category=='rain_without_night_mention':return 'rain' in tags and 'night' not in tags
 return category in tags

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--experiment',choices=['A','B','next50']);a=ap.parse_args()
 folder=ROOT/'reports'/a.experiment if a.experiment else ROOT/'reports'
 report=json.load(open(folder/'summary.json'));old=json.load(open(BASE/'reports/summary.json'))
 protocol=json.load(open(ROOT/'audit/protocol.json'))
 for ref in protocol['sources'].values():assert fm.sha(ref['path'])==ref['sha256']
 assert report['identity']['protocol_sha256']==fm.sha(ROOT/'audit/protocol.json')
 assert report['identity']['analysis_sha256']==fm.sha(ROOT/'code/analyze.py')
 assert report['identity']['math_sha256']==fm.sha(ROOT/'code/fidmath.py')
 scenes=json.load(open(ROOT/'audit/scenes.json'))
 aliases=[json.loads(s) for s in (ROOT/'audit/aliases.jsonl').read_text().splitlines()]
 aliases=[r for r in aliases if r['experiment'] in report['scope']]
 groups=[json.loads(s) for s in (ROOT/'audit/groups.jsonl').read_text().splitlines()]
 indices={r['group_id']:r['index'] for r in groups}
 needed={indices[r['group_id']]//32 for r in aliases}
 features=np.empty((len(groups),7,2048),np.float32);methods=Counter();identity=json.load(open(ROOT/'audit/extraction_smoke.json'))['identity']
 for cid in sorted(needed):
  p=ROOT/'features'/f'chunk_{cid:05d}.npz';j=json.load(open(p.with_suffix('.json')))
  assert j['identity']==identity and fm.sha(p)==j['npz_sha256']
  expected=groups[cid*32:(cid+1)*32]
  with np.load(p,allow_pickle=False) as z:
   assert z['group_ids'].tolist()==[g['group_id'] for g in expected]
   assert z['features'].dtype==np.float32 and np.isfinite(z['features']).all()
   features[cid*32:cid*32+len(expected)]=z['features']
  for r in j['records']:
   methods.update(r['methods'].values())
   for tau,e in r['replay_events'].items():
    assert e['dit_calls']==1 and e['latent_shape']==[1,16,1,72,128] and e['tau']==int(tau)
 pools={'main':aliases,
        'A_on_B_visible':[r for r in aliases if r['experiment']=='A' and r['b_visible_exposure']],
        'next50_edited_true':[r for r in aliases if r['experiment']=='next50' and r['edited']],
        'next50_edited_false':[r for r in aliases if r['experiment']=='next50' and not r['edited']],
        'Next50_main_log_independent':[r for r in aliases if r['experiment']=='next50' and r['log_independent_of_main34']]}
 old_lookup={('main',s['experiment'],s['version'],s['category']):s for s in old['summaries']}
 for pool,table in old['sensitivity_pools'].items():
  old_lookup.update({(pool,s['experiment'],s['version'],s['category']):s for s in table['summaries']})
 def rows_for(s):
  return [r for r in pools[s['pool']] if r['experiment']==s['experiment'] and r['version']==s['version'] and belongs(scenes[r['scene']]['tags'],s['category'])]
 def matrix(rows,variant):
  idx=np.array([indices[r['group_id']] for r in rows])
  if variant=='lpips_exposure_oracle':
   v=np.array([VARS.index(str(r['lpips_exposure_oracle_tau'])) for r in rows]);return features[idx,v,:]
  if isinstance(variant,dict):
   v=np.array([VARS.index(str(variant[r['scene']])) for r in rows]);return features[idx,v,:]
  return features[idx,VARS.index(str(variant)),:]
 counts_checked=0;folds_checked=0
 for s in report['summaries']:
  rows=rows_for(s)
  assert len(rows)==s['n_pairs'] and len({r['scene'] for r in rows})==s['n_scenes'] and len({r['log_token'] for r in rows})==s['n_logs']
  assert len({(r['scene'],r['exposure_token']) for r in rows})==s['n_exposures']
  old_s=old_lookup[(s['pool'],s['experiment'],s['version'],s['category'])]
  assert s['lpips_best_tau']==old_s['best_tau']
  old_f={f['heldout_log']:f for f in old_s['cross_validation']['folds']}
  population=[r for r in pools[s['pool']] if r['experiment']==s['experiment'] and r['version']==s['version']]
  for f in s['cross_validation']['folds']:
   donor={r['log_token'] for r in population if r['log_token']!=f['heldout_log']}
   if f['status']!='complete':assert not donor;continue
   tagged={r['log_token'] for r in population if r['log_token']!=f['heldout_log'] and belongs(scenes[r['scene']]['tags'],s['category'])}
   assert f['n_train_logs']==len(donor) and f['n_tag_train_logs']==len(tagged)
   o=old_f[f['heldout_log']]
   assert f['lpips_global_tau']==o['global_selected_tau'] and f['lpips_type_tau']==o['tag_selected_tau']
   assert f['fallback']==o['fallback']==(len(tagged)<2)
   assert set(f['scenes'])=={r['scene'] for r in rows if r['log_token']==f['heldout_log']}
   folds_checked+=1
  counts_checked+=1
 lookup={(s['pool'],s['experiment'],s['version'],s['category']):s for s in report['summaries']}
 checks=[]
 def compare(s,variant,expected,rows=None):
  rows=rows_for(s) if rows is None else rows
  start=time.monotonic();value=official_fid(matrix(rows,variant),matrix(rows,'gt'))
  error=abs(value-expected);assert error<1e-3,(s['experiment'],s['version'],s['category'],variant,value,expected)
  check={'pool':s['pool'],'experiment':s['experiment'],'version':s['version'],'category':s['category'],
         'variant':variant if not isinstance(variant,dict) else 'selected_policy_collection','n_pairs':len(rows),
         'reported_fid':expected,'independent_standard_fid':value,'absolute_error':error,'seconds':time.monotonic()-start}
  checks.append(check);print(json.dumps(check),flush=True)
 for exp in report['scope']:
  s=lookup[('main',exp,'production','all')]
  for variant in dict.fromkeys(['input','250',str(s['fid_best_tau']),'lpips_exposure_oracle']):
   compare(s,variant,s['curves'][variant]['fid'])
  if exp in ['A','B']:
   s=lookup[('main',exp,'5k','rain')]
   for variant in ['250',str(s['fid_best_tau'])]:
    compare(s,variant,s['curves'][variant]['fid'])
  s=lookup[('main',exp,'5k' if exp in ['A','B'] else 'production','rain' if exp in ['A','B'] else 'intersection')]
  eligible=s['cross_validation']['policies']['eligible_type_only']
  if eligible:
   fs=[f for f in s['cross_validation']['folds'] if f['status']=='complete' and not f['fallback']]
   by_log={f['heldout_log']:f for f in fs};rows=[r for r in rows_for(s) if r['log_token'] in by_log]
   for label in ['fid_global','fid_type','lpips_type']:
    selections={r['scene']:by_log[r['log_token']][label+'_tau'] for r in rows}
    compare(s,selections,eligible['fid'][label],rows)
 # A direct donor sweep checks all five choices for one entire-log exclusion.
 s=lookup[('main',report['scope'][-1],'production','all')]
 fold=next(f for f in s['cross_validation']['folds'] if f['status']=='complete')
 donors=[r for r in rows_for(s) if r['log_token']!=fold['heldout_log']]
 direct={}
 for t in GRID:direct[t]=official_fid(matrix(donors,t),matrix(donors,'gt'))
 direct_best=min(GRID,key=lambda t:(direct[t],abs(t-250),t))
 assert fold['fid_global_tau']==direct_best
 result={'status':'passed','summary_sha256':fm.sha(folder/'summary.json'),'verifier_sha256':fm.sha(__file__),
         'coverage':report['coverage'],'type_counts_checked':counts_checked,'original_lpips_folds_reconciled':folds_checked,
         'feature_method_counts_in_loaded_chunks':dict(methods),'numerical_checks':checks,
         'maximum_standard_fid_difference':max(c['absolute_error'] for c in checks),
         'direct_donor_sweep':{'experiment':s['experiment'],'heldout_log':fold['heldout_log'],'n_donors':len(donors),'fid':direct,'selected_tau':direct_best},
         'tolerance':1e-3}
 out=ROOT/'audit'/('verification_'+a.experiment+'.json' if a.experiment else 'results_verification.json')
 fm.save(out,result);print(json.dumps({'status':'passed','receipt':str(out),'checks':len(checks),'folds':folds_checked}),flush=True)
if __name__=='__main__':main()
