"""Source-verified pooled FID curves and leave-one-log-out global/type policies."""
import argparse,csv,json,time
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import fidmath as fm

ROOT=Path('/mnt/ojc/workplace2/dh_scene_tau/fid');BASE=ROOT.parent
GRID=[100,175,250,350,400];VARS=['gt','input']+[str(t) for t in GRID]+['lpips_exposure_oracle']
CATEGORIES=['all','night','rain','intersection','parking','construction','congestion','night_rain','rain_without_night_mention']
SCENES={};UNITS={};CURVES={};IDENTITY={}
LIMIT=threadpool_limits(limits=2)

def belongs(tags,category):
 if category=='all':return True
 if category=='night_rain':return 'night' in tags and 'rain' in tags
 if category=='rain_without_night_mention':return 'rain' in tags and 'night' not in tags
 return category in tags

def choose(curves):return min(GRID,key=lambda t:(curves[str(t)]['fid'],abs(t-250),t))
def lpips_choice(units):return min(GRID,key=lambda t:(np.mean([u['lpips'][GRID.index(t)] for u in units]),abs(t-250),t))
def curve_key(units):return fm.digest({'identity':IDENTITY,'units':sorted(u['uid'] for u in units)})
def curve_for(units):return CURVES[curve_key(units)]
def gain(base,score):return {'absolute':float(base-score),'relative':float((base-score)/base) if base else None}
def groups_by_log(units):
 result=defaultdict(list)
 for u in units:result[u['log_token']].append(u)
 return dict(result)

def curve_task(units):
 key=curve_key(units);path=ROOT/'cache/curves'/f'{key}.json'
 if path.exists():
  j=json.load(open(path));assert j['identity']==IDENTITY and j['unit_ids']==sorted(u['uid'] for u in units)
  return key,j
 ref=fm.merge([u['moments'][0] for u in units]);root,diagnostic=fm.covariance_root(ref['sigma'])
 curves={}
 for v in range(1,len(VARS)):
  stats=fm.merge([u['moments'][v] for u in units]);curves[VARS[v]]=fm.fid(stats,ref,root)
 result={'status':'complete','identity':IDENTITY,'unit_ids':sorted(u['uid'] for u in units),'n_pairs':ref['n'],'curves':curves,'best_tau':choose(curves),'root_diagnostic':diagnostic}
 fm.save(path,result);return key,result

def policy_task(units,decisions,label):
 # Selected outputs retain every paired record and the corresponding GT weight.
 spec=sorted((u['uid'],decisions[u['scene']]) for u in units)
 key=fm.digest({'identity':IDENTITY,'policy':spec});path=ROOT/'cache/policies'/f'{key}.json'
 if path.exists():
  j=json.load(open(path));assert j['identity']==IDENTITY and j['spec']==[list(x) for x in spec];return j
 ref=fm.merge([u['moments'][0] for u in units])
 selected=fm.merge([u['moments'][VARS.index(str(decisions[u['scene']]))] for u in units])
 result={'identity':IDENTITY,'spec':spec,'n_pairs':ref['n'],**fm.fid(selected,ref)}
 fm.save(path,result);return result

def load_sources(experiments):
 protocol=json.load(open(ROOT/'audit/protocol.json'))
 for ref in protocol['sources'].values():assert fm.sha(ref['path'])==ref['sha256'],ref['path']
 aliases=[json.loads(s) for s in (ROOT/'audit/aliases.jsonl').read_text().splitlines()]
 aliases=[a for a in aliases if a['experiment'] in experiments]
 groups=[json.loads(s) for s in (ROOT/'audit/groups.jsonl').read_text().splitlines()]
 by_id={j['group_id']:j for j in groups};need={a['group_id'] for a in aliases};indices={g:by_id[g]['index'] for g in need}
 required_chunks={idx//32 for idx in indices.values()}
 data=np.empty((len(groups),7,2048),dtype=np.float32);chunk_sha={}
 expected_identity=json.load(open(ROOT/'audit/extraction_smoke.json'))['identity']
 for cid in sorted(required_chunks):
  p=ROOT/'features'/f'chunk_{cid:05d}.npz';meta=p.with_suffix('.json')
  assert meta.exists(),f'Feature chunk not yet complete: {cid}'
  j=json.load(open(meta));assert j['status']=='complete' and j['identity']==expected_identity
  assert fm.sha(p)==j['npz_sha256'];chunk_sha[cid]=j['npz_sha256']
  with np.load(p,allow_pickle=False) as z:
   expected=[g['group_id'] for g in groups[cid*32:(cid+1)*32]]
   assert z['group_ids'].tolist()==expected==j['group_ids']
   assert z['features'].shape==(len(expected),7,2048) and z['features'].dtype==np.float32 and np.isfinite(z['features']).all()
   data[cid*32:cid*32+len(expected)]=z['features']
 scores={}
 for line in (BASE/'tables/metrics.jsonl').open():
  x=json.loads(line)
  if x['experiment'] not in experiments:continue
  k=(x['experiment'],x['version'],x['key']);scores.setdefault(k,{})[x['tau']]=x['lpips']
 for a in aliases:
  a['feature_index']=indices[a['group_id']];a['lpips']=scores[(a['experiment'],a['version'],a['key'])]
  assert set(a['lpips'])==set(GRID)
 return protocol,aliases,groups,data,chunk_sha

def make_units(aliases,data,chunk_sha):
 pools={'main':aliases}
 if any(a['experiment']=='A' for a in aliases):pools['A_on_B_visible']=[a for a in aliases if a['experiment']=='A' and a['b_visible_exposure']]
 if any(a['experiment']=='next50' for a in aliases):
  pools['next50_edited_true']=[a for a in aliases if a['experiment']=='next50' and a['edited']]
  pools['next50_edited_false']=[a for a in aliases if a['experiment']=='next50' and not a['edited']]
  pools['Next50_main_log_independent']=[a for a in aliases if a['experiment']=='next50' and a['log_independent_of_main34']]
 groups=defaultdict(list)
 for pool,rows in pools.items():
  for a in rows:groups[(pool,a['experiment'],a['version'],a['scene'])].append(a)
 def one(entry):
  key,rows=entry;pool,exp,version,scene=key
  ids=[r['feature_index'] for r in rows]
  moments=[fm.moment(data[ids,v,:]) for v in range(7)]
  choices=np.array([VARS.index(str(r['lpips_exposure_oracle_tau'])) for r in rows])
  moments.append(fm.moment(data[np.array(ids),choices,:]))
  by_exposure=defaultdict(list)
  for r in rows:by_exposure[r['exposure_token']].append(r)
  lpips=[float(np.mean([np.mean([r['lpips'][t] for r in variants]) for variants in by_exposure.values()])) for t in GRID]
  uid=fm.digest({'pool':pool,'exp':exp,'version':version,'scene':scene,'pairs':[(r['key'],r['group_id'],r['lpips_exposure_oracle_tau']) for r in rows],'chunks':[(c,chunk_sha[c]) for c in sorted({i//32 for i in ids})]})
  return key,{'uid':uid,'scene':scene,'log_token':rows[0]['log_token'],'tags':SCENES[scene]['tags'],'n_pairs':len(rows),'n_exposures':len(by_exposure),'moments':moments,'lpips':lpips}
 with ThreadPoolExecutor(max_workers=8) as pool:
  futures=[pool.submit(one,entry) for entry in groups.items()]
  for i,f in enumerate(as_completed(futures),1):
   key,unit=f.result();UNITS[key]=unit
   if i%10==0 or i==len(futures):print(json.dumps({'stage':'scene_moments','done':i,'total':len(futures)}),flush=True)
 return pools

def inventories():
 groups=defaultdict(list)
 for (pool,exp,version,scene),u in UNITS.items():groups[(pool,exp,version)].append(u)
 for units in groups.values():units.sort(key=lambda u:u['scene'])
 return dict(groups)

def schedule_curves(inventory):
 tasks={}
 def add(units):
  if units:tasks.setdefault(curve_key(units),units)
 for population in inventory.values():
  for u in population:add([u])
  for category in CATEGORIES:
   subset=[u for u in population if belongs(u['tags'],category)]
   if not subset:continue
   add(subset)
   for log,heldout in groups_by_log(subset).items():
    train=[u for u in population if u['log_token']!=log]
    tagged=[u for u in train if belongs(u['tags'],category)]
    if train:
     add(train);add(heldout)
     if len(groups_by_log(tagged))>=2:add(tagged)
 print(json.dumps({'stage':'fid_curves','tasks':len(tasks)}),flush=True)
 with ThreadPoolExecutor(max_workers=8) as pool:
  futures=[pool.submit(curve_task,units) for units in tasks.values()]
  for i,f in enumerate(as_completed(futures),1):
   key,result=f.result();CURVES[key]=result
   if i%10==0 or i==len(futures):
    event={'stage':'fid_curves','done':i,'total':len(futures),'time':time.time()};fm.save(ROOT/'logs/analysis_status.json',event);print(json.dumps(event),flush=True)

def evaluate_category(label,population,category):
 pool,exp,version=label;subset=[u for u in population if belongs(u['tags'],category)]
 if not subset:return None
 desc=curve_for(subset);folds=[];decisions={k:{} for k in ['fixed250','fid_global','fid_type','lpips_global','lpips_type']};eligible=[]
 for log,heldout in sorted(groups_by_log(subset).items()):
  train=[u for u in population if u['log_token']!=log]
  tagged=[u for u in train if belongs(u['tags'],category)]
  if not train:
   folds.append({'heldout_log':log,'status':'no_other_log','scenes':[u['scene'] for u in heldout]});continue
  global_tau=curve_for(train)['best_tau'];supported=len(groups_by_log(tagged))>=2
  type_tau=curve_for(tagged)['best_tau'] if supported else None
  lg=lpips_choice(train);lt=lpips_choice(tagged) if supported else None
  selections={'fixed250':250,'fid_global':global_tau,'fid_type':type_tau if supported else global_tau,'lpips_global':lg,'lpips_type':lt if supported else lg}
  for u in heldout:
   for k,t in selections.items():decisions[k][u['scene']]=t
  if supported:eligible.extend(heldout)
  hc=curve_for(heldout)['curves']
  folds.append({'heldout_log':log,'status':'complete','scenes':[u['scene'] for u in heldout],'n_pairs':sum(u['n_pairs'] for u in heldout),'n_train_logs':len(groups_by_log(train)),'n_tag_train_logs':len(groups_by_log(tagged)),
                'fid_global_tau':global_tau,'fid_type_tau':type_tau,'lpips_global_tau':lg,'lpips_type_tau':lt,'fallback':not supported,
                'heldout_fid':{k:hc[str(t)]['fid'] for k,t in selections.items()}})
 scored=[u for u in subset if u['scene'] in decisions['fixed250']]
 policy={}
 for scope,units in [('all_with_fallback',scored),('eligible_type_only',eligible)]:
  if not units:policy[scope]=None;continue
  values={}
  for k,selection in decisions.items():values[k]=policy_task(units,selection,k)['fid']
  policy[scope]={'n_scenes':len(units),'n_logs':len(groups_by_log(units)),'n_pairs':sum(u['n_pairs'] for u in units),'fid':values,
                 'fid_type_gain_vs_fid_global':gain(values['fid_global'],values['fid_type']),
                 'fid_type_gain_vs250':gain(values['fixed250'],values['fid_type']),
                 'fid_global_gain_vs250':gain(values['fixed250'],values['fid_global']),
                 'lpips_type_gain_vs_lpips_global':gain(values['lpips_global'],values['lpips_type'])}
 signs=[f['heldout_fid']['fid_global']-f['heldout_fid']['fid_type'] for f in folds if f['status']=='complete' and not f['fallback']]
 return {'pool':pool,'experiment':exp,'version':version,'category':category,'n_scenes':len(subset),'n_logs':len(groups_by_log(subset)),'n_pairs':sum(u['n_pairs'] for u in subset),'n_exposures':sum(u['n_exposures'] for u in subset),
          'scenes':[u['scene'] for u in subset],'curves':desc['curves'],'fid_best_tau':desc['best_tau'],'lpips_best_tau':lpips_choice(subset),
          'gain_vs250':gain(desc['curves']['250']['fid'],desc['curves'][str(desc['best_tau'])]['fid']),
          'scene_best_histogram':dict(Counter(str(curve_for([u])['best_tau']) for u in subset)),
          'cross_validation':{'role':'exploratory entire-log exclusion; pooled paired-record FID, not a mean of scene FIDs','minimum_other_tag_logs':2,'n_eligible_type_scenes':len(eligible),'n_fallback_scenes':len(scored)-len(eligible),'n_scored_scenes':len(scored),'type_vs_global_log_signs':{'positive':sum(x>1e-3 for x in signs),'negative':sum(x< -1e-3 for x in signs),'within_numerical_tolerance':sum(abs(x)<=1e-3 for x in signs),'sign_tolerance_role':'numerical resolution 1e-3 FID, not an effect-size threshold'},'policies':policy,'folds':folds}}

def export(result,folder):
 fm.save(folder/'summary.json',result)
 def csv_file(name,rows):
  if not rows:return
  fields=list(dict.fromkeys(k for r in rows for k in r))
  with (folder/name).open('w',encoding='utf-8-sig',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
   for r in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
 curves=[];types=[];folds=[]
 for s in result['summaries']:
  base={k:s[k] for k in ['pool','experiment','version','category','n_scenes','n_logs','n_pairs','n_exposures']}
  for v,c in s['curves'].items():curves.append({**base,'variant':v,**c})
  types.append({**base,'fid_best_tau':s['fid_best_tau'],'lpips_best_tau':s['lpips_best_tau'],'gain_vs250':s['gain_vs250'],'scene_best_histogram':s['scene_best_histogram'],'cv':s['cross_validation']['policies']})
  for f in s['cross_validation']['folds']:folds.append({**base,**f})
 csv_file('type_curves.csv',curves);csv_file('type_summary.csv',types);csv_file('cv_folds.csv',folds)
 csv_file('per_scene.csv',result['per_scene']);csv_file('paired_group_shifts.csv',result['paired_group_shifts'])

def self_test():
 out=fm.self_test()
 fixture=[{'scene':'a','log_token':'L1','tags':['rain'],'lpips':[0,4,5,6,7]},
          {'scene':'b','log_token':'L1','tags':[],'lpips':[0,4,5,6,7]},
          {'scene':'c','log_token':'L2','tags':['rain'],'lpips':[9,8,7,0,8]},
          {'scene':'d','log_token':'L3','tags':['rain'],'lpips':[9,8,7,0,8]}]
 train=[u for u in fixture if u['log_token']!='L1'];assert lpips_choice(train)==350 and len(groups_by_log(train))==2
 train=[u for u in fixture if u['log_token']!='L2'];assert len(groups_by_log([u for u in train if belongs(u['tags'],'rain')]))==2
 assert not belongs(['rain','night'],'rain_without_night_mention') and belongs(['rain','night'],'night_rain')
 out.update(policy_split_fixture='heldout sibling scenes excluded; correct donor-log support',analysis_sha256=fm.sha(__file__),math_sha256=fm.sha(fm.__file__))
 fm.save(ROOT/'audit/analysis_self_test.json',out);print(json.dumps(out),flush=True)

def main():
 global IDENTITY,SCENES
 ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--experiment',choices=['A','B','next50']);a=ap.parse_args()
 if a.self_test:self_test();return
 self_receipt=json.load(open(ROOT/'audit/analysis_self_test.json'));assert self_receipt['analysis_sha256']==fm.sha(__file__) and self_receipt['math_sha256']==fm.sha(fm.__file__)
 experiments=[a.experiment] if a.experiment else ['A','B','next50']
 protocol,aliases,groups,data,chunks=load_sources(experiments)
 IDENTITY={'protocol_sha256':fm.sha(ROOT/'audit/protocol.json'),'analysis_sha256':fm.sha(__file__),'math_sha256':fm.sha(fm.__file__)}
 SCENES=json.load(open(ROOT/'audit/scenes.json'))
 make_units(aliases,data,chunks);del data
 inventory=inventories();schedule_curves(inventory)
 tasks=[(label,population,c) for label,population in inventory.items() for c in CATEGORIES if any(belongs(u['tags'],c) for u in population)]
 summaries=[]
 with ThreadPoolExecutor(max_workers=8) as pool:
  futures=[pool.submit(evaluate_category,*args) for args in tasks]
  for i,f in enumerate(as_completed(futures),1):
   summaries.append(f.result())
   if i%5==0 or i==len(futures):
    event={'stage':'oof_policies','done':i,'total':len(futures),'time':time.time()};fm.save(ROOT/'logs/analysis_status.json',event);print(json.dumps(event),flush=True)
 summaries.sort(key=lambda s:(s['pool'],s['experiment'],s['version'],CATEGORIES.index(s['category'])))
 per_scene=[]
 for (pool,exp,version,scene),u in sorted(UNITS.items()):
  curve=curve_for([u]);per_scene.append({'pool':pool,'experiment':exp,'version':version,'scene':scene,'log_token':u['log_token'],'tags':u['tags'],'n_pairs':u['n_pairs'],'n_exposures':u['n_exposures'],'fid_best_tau':curve['best_tau'],'lpips_best_tau':lpips_choice([u]),'fid_250':curve['curves']['250']['fid'],'fid_best':curve['curves'][str(curve['best_tau'])]['fid'],'gain_vs250':gain(curve['curves']['250']['fid'],curve['curves'][str(curve['best_tau'])]['fid']),'curves':curve['curves']})
 lookup={(s['pool'],s['experiment'],s['version'],s['category']):s for s in summaries};shifts=[]
 for (pool,exp,version,category),s in lookup.items():
  if version!='production' or exp=='next50':continue
  other=lookup[(pool,exp,'5k',category)];p=s['fid_best_tau'];q=other['fid_best_tau']
  assert s['n_pairs']==other['n_pairs'] and s['scenes']==other['scenes']
  shifts.append({'pool':pool,'experiment':exp,'category':category,'n_pairs_per_version':s['n_pairs'],'production_best_tau':p,'5k_best_tau':q,'delta_tau':q-p,'grid_slot_shift':GRID.index(q)-GRID.index(p),'production_fid_at_production_best':s['curves'][str(p)]['fid'],'production_fid_at_5k_best':s['curves'][str(q)]['fid'],'5k_fid_at_production_best':other['curves'][str(p)]['fid'],'5k_fid_at_5k_best':other['curves'][str(q)]['fid'],'production_cross_penalty':s['curves'][str(q)]['fid']-s['curves'][str(p)]['fid'],'5k_cross_penalty':other['curves'][str(p)]['fid']-other['curves'][str(q)]['fid']})
 result={'status':'complete' if not a.experiment else 'complete_experiment_subset','created_utc':datetime.now(timezone.utc).isoformat(),'identity':IDENTITY,'scope':experiments,'grid':GRID,'metric':'standard pooled FID, Inception-v3-compat2048, float64 covariance','selection_role':'post hoc exploratory entire-acquisition-log cross-validation; no untouched-test claim','coverage':{'paired_records':len(aliases),'unique_input_gt_groups':len({x['group_id'] for x in aliases}),'scenes':len({x['scene'] for x in aliases}),'logs':len({x['log_token'] for x in aliases}),'feature_chunks':len(chunks)},'summaries':summaries,'per_scene':per_scene,'paired_group_shifts':shifts,'limitations':protocol['limitations']+['Sensitivity-pool oracle FID evaluates the frozen full-pool LPIPS exposure-oracle choices; it is not a FID upper bound.']}
 folder=ROOT/'reports' if not a.experiment else ROOT/'reports'/a.experiment;folder.mkdir(exist_ok=True)
 export(result,folder);fm.save(ROOT/'logs/analysis_status.json',{'status':result['status'],'folder':str(folder),'coverage':result['coverage'],'summaries':len(summaries)})
 print(json.dumps({'status':result['status'],'folder':str(folder),'coverage':result['coverage'],'summaries':len(summaries)}),flush=True)

if __name__=='__main__':main()
