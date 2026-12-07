"""Review-requested evidence audit. No model execution; no test score reads.
All writes use audit/review_* names. Fixed manifests/quality_groups stay untouched.
"""
from __future__ import annotations
import collections
import concurrent.futures
import datetime
import hashlib
import json
import pickletools
import zipfile
from pathlib import Path
from PIL import Image

R=Path('/mnt/ojc/workplace2');ROOT=R/'dh_tau';A=ROOT/'audit'
D=R/'dataset/new/versions/production_fd16d868f91f8388'
NOW=datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(p):return json.loads(Path(p).read_text())
def readl(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x]
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()
def save(name,x):
 p=A/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n');tmp.replace(p)
def main():
 rows={s:{x['exposure_id']:x for x in readl(A/f'{s}.jsonl')} for s in ['val','test']}
 groups={g['group_id']:g for g in readl(D/'metadata/groups.jsonl')}
 frames={f['group_id']:f for f in readl(A/'source_indexes/frames.jsonl')}
 windows=readl(A/'source_indexes/windows.jsonl')
 # Joint camera window clustering, overlap closed before restriction to research split.
 parents={e:e for f in frames.values() for e in [v['exposure_id'] for v in f['camera_views']]}
 refs=collections.defaultdict(set)
 def find(x):
  while parents[x]!=x:parents[x]=parents[parents[x]];x=parents[x]
  return x
 def union(a,b):
  a,b=find(a),find(b)
  if a!=b:parents[max(a,b)]=min(a,b)
 physical=collections.defaultdict(list)
 for frame in frames.values():
  for view in frame['camera_views']:physical[view['sample_data_token']].append(view['exposure_id'])
 for ids in physical.values():
  for eid in ids:union(ids[0],eid)
 for w in windows:
  ids=sorted({v['exposure_id'] for gid in w['group_ids'] for v in frames[gid]['camera_views']})
  for eid in ids:
   refs[eid].add(w['window_id']);union(ids[0],eid)
 comps=collections.defaultdict(list)
 for e in parents:comps[find(e)].append(e)
 cluster_names={key:'window_component_'+hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()[:20] for key,ids in comps.items()}
 clusters={'schema_version':2,'created_utc':NOW,'method':'Connected components of all source windows, all six cameras grouped jointly; windows sharing any exposure ID OR physical sample_data_token merge; no score-based clustering.',
  'inference':'Within-scene block resampling is conditional on these observed scenes; adjacent distinct windows may remain correlated. Four-scene uncertainty/generalization remains limited.',
  'source_sha256':sha(A/'source_indexes/windows.jsonl'),'assignments':{},'coverage':{}}
 for split,rs in rows.items():
  out={e:{'scene':r['scene'],'cluster_id':cluster_names[find(e)],'source_window_ids':sorted(refs[e])} for e,r in rs.items()}
  by=collections.defaultdict(list)
  for e,x in out.items():by[x['cluster_id']].append(e)
  assert all(len({rs[e]['scene'] for e in ids})==1 for ids in by.values())
  clusters['assignments'][split]=out
  clusters['coverage'][split]={'frames':len(out),'clusters':len(by),'clusters_by_scene':dict(collections.Counter(rs[v[0]]['scene'] for v in by.values())),
   'size_distribution':dict(collections.Counter(len(v) for v in by.values())),'all_fixed_ids_covered':True,
   'overlap_merged_clusters':sum(len({wid for e in ids for wid in refs[e]})>1 for ids in by.values())}
 save('review_clusters.json',clusters);print('clusters ready',clusters['coverage'],flush=True)
 # Audit retained original 2355 rows only; cutoff precedes resumed generation.
 pause=read(A/'paused_partial_validation.json');cut=datetime.datetime.fromisoformat(pause['checked_utc']).timestamp()
 preserved=[]
 for t in [50,100,175,250,350,500,750]:
  directory=ROOT/f'runs/single/val/tau_{t}'
  identity=read(directory/'identity.json');ih=digest(identity)
  assert identity['manifest_sha256']==sha(A/'val.jsonl') and identity['protocol_sha256']==sha(A/'protocol.json')
  assert identity['core_sha256']==sha(ROOT/'code/core.py') and identity['scan_sha256']==sha(ROOT/'code/scan.py')
  paths=[p for p in (directory/'rows').glob('*.json') if p.stat().st_mtime<=cut]
  assert len(paths)==next(x['validated_rows'] for x in pause['val'] if x['tau']==t),(t,len(paths))
  for p in sorted(paths):
   row=read(p);assert row['identity_sha256']==ih and row['tau']==t and row['dit_calls']==1
   m=rows['val'][row['id']];assert row['scene']==m['scene'] and row['camera']==m['camera']
   preserved.append({'tau':t,'id':row['id'],'row_path':str(p),'row_sha256':sha(p),
    'image_path':str(directory/'images'/f'{row["id"]}.png'),'expected_image_sha256':row['image_sha256'],
    'has_recorded_sigma_hook':any(k.startswith('sigma') for k in row)})
 assert len(preserved)==2355
 image_tasks={x['image_path']:(x['expected_image_sha256'],(1024,576)) for x in preserved}
 for eid in {x['id'] for x in preserved}:
  m=rows['val'][eid]
  for role in ['input','gt']:image_tasks[m['paths'][role]]=(m['files'][role]['sha256'],(1600,900))
 def verify(item):
  path,(expected,size)=item;assert sha(path)==expected,path
  with Image.open(path) as im:im.load();assert im.size==size and im.mode=='RGB',(path,im.mode,im.size)
  return {'path':path,'sha256':expected,'size':list(size),'status':'passed'}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:checked=list(pool.map(verify,image_tasks.items()))
 proto=read(A/'protocol.json');smoke=read(A/'smoke.json')
 assert smoke['status']=='passed' and smoke['protocol_sha256']==sha(A/'protocol.json')
 assert proto['wrapper_sha256']==sha(ROOT/'code/pix2pix_turbo_harmonizer.py')
 assert proto['metric_source_sha256']==sha(ROOT/'code/core.py')
 assert proto['weights_sha256']==sha(proto['model_weights'])
 checks={'protocol_sha256':sha(A/'protocol.json'),'core_sha256':sha(ROOT/'code/core.py'),'scan_sha256':sha(ROOT/'code/scan.py'),
  'wrapper_sha256':sha(ROOT/'code/pix2pix_turbo_harmonizer.py'),'weights_sha256':proto['weights_sha256']}
 pa={'schema_version':1,'created_utc':NOW,'status':'passed','cutoff_utc':pause['checked_utc'],'candidate_rows':len(preserved),
  'unique_input_frames':len({x['id'] for x in preserved}),'decoded_and_hashed_files':len(checked),'identity':checks,
  'scope':'Retained 2355 validation candidate records and their original source/GT byte hashes, decoded RGB dimensions, output PNG hashes. No test candidate scores read.',
  'sigma_evidence':{'per_frame_hooks_present':sum(x['has_recorded_sigma_hook'] for x in preserved),
   'limitation':'Preserved rows do not store per-frame sigma. Cannot retroactively call their sigma directly observed. Frozen scan source sets model.timesteps before each candidate; independent smoke hooks verified all7 actual sigma/DiT conditions.',
   'smoke_sha256':sha(A/'smoke.json'),'actual_conditions':[{'tau':e['tau'],'sigma_actual':e['sigma_actual'],'dit_time_actual':e['dit_time_actual'],'dit_calls':e['dit_calls']} for e in smoke['events']]},
  'records':preserved,'verified_files':checked}
 save('review_preserved_audit.json',pa);print('preserved rows passed',len(preserved),flush=True)
 # Non-executing checkpoint metadata inspection; do not confuse other users' finetune logs with this downloaded weight.
 with zipfile.ZipFile(proto['model_weights']) as z:
  member=next(n for n in z.namelist() if n.endswith('data.pkl'));blob=z.read(member)
  strings=[arg for op,arg,pos in pickletools.genops(blob) if op.name in ['BINUNICODE','SHORT_BINUNICODE','UNICODE']]
  times=[s for s in strings if any(term in s.lower() for term in ['timestep','training_args','hyperparam'])]
 training={'schema_version':1,'created_utc':NOW,'checkpoint_sha256':proto['weights_sha256'],
  'official_recipe_fixed_tau':250,'official_recipe_source':str(R/'diffusion_harmonizer/official/README.md'),
  'official_recipe_lines':[150,155],'training_code_source':str(R/'diffusion_harmonizer/official/src/train_pix2pix_turbo_harmonizer.py'),
  'training_code_behavior':'Constructs model with args.timestep once; forward reads self.timesteps; no timestep resampling found in this training path.',
  'parser_default_caution':'utils/training_utils.py default is999; official README explicitly overrides250. Parser default alone does not establish weight training distribution.',
  'checkpoint_container_member':member,'checkpoint_pickle_sha256':hashlib.sha256(blob).hexdigest(),
  'checkpoint_time_metadata_strings':times,'exact_checkpoint_training_tau_distribution':'not independently recoverable from available local checkpoint metadata/training logs',
  'upstream_release_provenance':read(A/'upstream_weights.json')[0],
  'recommended_wording':'公开官方训练配方使用固定250；本实验加载经哈希锁定的官方发布权重。该具体pkl完整训练时间条件分布未获独立日志核实，非250是相对公开配方的推理条件外推。',
  'feasibility_scope':'Inference-time selection for frozen released model; not proof a learned input router can realize GT oracle, and not evidence of task training over all7 conditions.'}
 save('review_training_conditions.json',training)
 # All fixed exposures: source-backed mask references and instance identity provenance.
 memberships=collections.defaultdict(list)
 for g in groups.values():
  for v in g['views']:memberships[v['exposure_id']].append((g,v))
 mask_index={'schema_version':1,'created_utc':NOW,'splits':{},'semantics':{
  'visible_pair_mask':'union visible inserted asset alpha; not degradation truth',
  'native_actor_alpha':'rendered original actor alpha, not GT semantic segmentation',
  'unoccluded_asset_alpha':'inserted asset alpha rendered without native occlusion',
  'edit_envelope':'declared local editing support; source mask, not correctness/defect label',
  'outside_union':'Conservative non-edit-support region: complement of union over all referenced groups and visible pair mask. It is not guaranteed correct background.'},
  'recommended_resampling':'Threshold any positive source byte, area downsample binary mask and threshold >0, then dilate for interpolation/flow uncertainty; freeze same masks for all tau.',
  'verification_scope':'Actual byte SHA256 plus decoded single-channel1600x900 dimensions for every referenced mask.'}
 mask_jobs={};plans={};asset_stats={}
 for split,rs in rows.items():
  out={};stats=collections.Counter()
  for eid,m in rs.items():
   entry={'scene':m['scene'],'camera':m['camera'],'edited':m['edited'],'visible_pair_mask':{'path':m['paths']['mask'],'sha256':m['files']['mask']['sha256']},'groups':[]}
   mask_jobs[m['paths']['mask']]=m['files']['mask']['sha256']
   for g,v in memberships[eid]:
    masks={k:{'path':str(D/g['auxiliary_masks'][m['camera']][k]['path']),'sha256':g['auxiliary_masks'][m['camera']][k]['sha256']} for k in ['native_actor_alpha','unoccluded_asset_alpha','edit_envelope']}
    for k,x in masks.items():mask_jobs[x['path']]=x['sha256']
    members=[]
    for token,member in g['members'].items():
     path=D/member['plan']
     if str(path) not in plans:
      p=read(path);assert sha(path)==member['plan_sha256']
      obs=p.get('source_observation',{});prod=obs.get('production_identity',{})
      plans[str(path)]={'plan_sha256':member['plan_sha256'],'instance_token':p.get('instance_token'),
       'source_observation_instance':obs.get('instance_token'),'production_identity':prod,'asset_id':p.get('asset_id'),
       'asset_path':p.get('asset'),'quality_approved':p.get('quality_approved'),
       'same_instance_reference_claim':p.get('instance_token')==obs.get('instance_token') and prod.get('status')=='matched'}
     members.append({'instance_token':token,'plan_path':str(path),'identity_reference_claim':plans[str(path)]['same_instance_reference_claim']})
    entry['groups'].append({'group_id':g['group_id'],'masks':masks,'members':members})
   stats['edited' if m['edited'] else 'unedited']+=1
   stats['input_equals_target']+=m['files']['input']['sha256']==m['files']['target']['sha256']
   stats['all_members_same_instance_reference_claim']+=all(x['identity_reference_claim'] for g in entry['groups'] for x in g['members'])
   out[eid]=entry
  mask_index['splits'][split]=out;asset_stats[split]=dict(stats)
 def verify_mask(item):
  path,expected=item;assert sha(path)==expected,path
  with Image.open(path) as im:
   im.load();assert im.size==(1600,900) and len(im.getbands())==1,(path,im.mode,im.size)
  return True
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:assert all(pool.map(verify_mask,mask_jobs.items()))
 mask_index['verified_mask_files']=len(mask_jobs);save('review_masks.json',mask_index)
 save('review_asset_gt_semantics.json',{'created_utc':NOW,'coverage':asset_stats,'plans':plans,
  'interpretation':'Metadata links generated replacement assets to the same physical instance reference in source images. This establishes intended identity correspondence, not exact geometry, appearance or lighting equality to each target exposure. quality_approved flags are not exhaustive visual validation.',
  'full_reference_asset_roi_name':'Visible inserted-asset bounding-box context crop versus original real exposure; reconstruction/reference discrepancy diagnostic, not asset-identity fidelity or pure illumination quality.',
  'recommendations':['Report edited and unedited strata; unedited input=target isolates unedited reconstruction relative to photograph but may still contain reconstruction artifacts.','Keep full-frame LPIPS as locked operational target; it mixes reconstruction, editing and generated-asset discrepancy.','Evaluate fixed non-edit-support region using audited union masks separately. Do not label1-visible_mask as correct background.','If asset is genuinely different category/identity from GT, do not claim its full-reference improvement as identity preservation; use visual/source-reference checks.'],
  'verified_mask_files':len(mask_jobs)})
 print('masks ready',len(mask_jobs),asset_stats,flush=True)
 # Snapshot currently existing alternate stages; only metadata-matched IDs, no scores and no rendering.
 stage_summaries={};stage_matches={}
 for stage in sorted((R/'dataset/degraded').iterdir()):
  root=(stage/'current').resolve();p=root/'metadata/exposures.jsonl'
  if not p.exists():continue
  records=readl(p);gs=readl(root/'metadata/groups.jsonl');gm={g['variant_group_id']:g for g in gs}
  matching={s:[] for s in rows};checks={}
  for g in gs:
   source=groups[g['source_group_id']]
   same=sorted(g['instance_tokens'])==sorted(source['instance_tokens']) and all(m['plan_sha256']==source['members'][m['instance_token']]['plan_sha256'] and m['motion_sha256']==source['members'][m['instance_token']]['motion_sha256'] for m in g['members'])
   checks[g['variant_group_id']]=same
  for v in records:
   for split,rs in rows.items():
    eid=v['source_exposure_id']
    if eid not in rs:continue
    base=rs[eid]
    assert all(base[k]==v[k] for k in ['scene','camera','timestamp_us','sample_data_token'])
    assert base['files']['gt']['sha256']==v['files']['gt']['sha256']
    assert all(checks[g['variant_group_id']] for g in v['groups'])
    matching[split].append({'source_exposure_id':eid,'variant_pair_id':v['variant_pair_id'],'scene':v['scene'],'camera':v['camera'],
     'timestamp_us':v['timestamp_us'],'stage_id':v['stage_id'],'checkpoint_step':v['checkpoint']['step'],
     'checkpoint_sha256':v['checkpoint']['checkpoint_sha256'],'groups':[g['variant_group_id'] for g in v['groups']],
     'paths':{k:str(root/x['path']) for k,x in v['files'].items()},'files':v['files']})
  stage_summaries[stage.name]={'root':str(root),'published_exposures':len(records),'published_groups':len(gs),
   'exposures_sha256':sha(p),'groups_sha256':sha(root/'metadata/groups.jsonl'),'coverage':read(root/'metadata/coverage.json'),
   'fixed_matches':{s:{'count':len(v),'by_scene':dict(collections.Counter(x['scene'] for x in v))} for s,v in matching.items()},
   'controls_verified':'Metadata same scene/camera/exposure/timestamp/GT hash/member identities/asset plan and motion hashes.',
   'remaining_controls':'Actual input/GT bytes for a chosen subset; source/replay rendering code and capture calibration equivalence; independently initialized shorter training is not guaranteed exact prefix checkpoint of original run. Iteration number alone does not establish degradation quality order.'}
  stage_matches[stage.name]=matching
 save('review_existing_stages.json',{'created_utc':NOW,'stages':stage_summaries,'matched_records':stage_matches,
  'scope':'No additional pairs generated or included in main val/test. Existing variants can support a separately frozen diagnostic once remaining controls verified; all content IDs must stay within fixed val/test membership.'})
 print('stage inspection ready',{s:x['fixed_matches'] for s,x in stage_summaries.items()},flush=True)
 summary={'created_utc':NOW,'status':'passed','preserved_rows':2355,'training_exact_distribution':'unverified; official recipe250',
  'clusters':clusters['coverage'],'asset_counts':asset_stats,'mask_files':len(mask_jobs),'existing_stage_matches':{s:x['fixed_matches'] for s,x in stage_summaries.items()},
  'test_candidate_scores_read':False,'frozen_existing_manifests_or_quality_groups_modified':False,'script_sha256':sha(__file__)}
 save('review_evidence_summary.json',summary)
 (A/'review_证据与边界.md').write_text('''# 审查补充证据\n\n旧2355条验证候选逐条核对了身份、输出PNG哈希与解码，涉及的原输入和GT重新计算了字节哈希。protocol、core、scan、wrapper和5GB官方权重哈希一致。旧记录没有逐帧sigma hook，不能补写成逐帧实测；已有独立smoke在七个候选实测sigma和DiT条件，扫描代码逐次修改真正被读取的self.timesteps。\n\n公开官方训练配方显式使用固定250，训练入口把args.timestep传入模型后没有每步重采样。但该具体发布pkl没有可恢复的timestep训练参数字符串，现有下载哈希证据不等于完整训练日志。因此精确训练条件分布标为未独立核实。\n\n资产计划中的source_observation与production_identity把生成资产绑定到原物理实例，属于预期身份对应；它不能证明生成资产几何、纹理、颜色与每张GT完全一致。asset_*应称资产及上下文裁剪对原实拍的差异诊断，不能称纯光照质量或严格资产身份保真。未编辑样本另列更容易解释。\n\nreview_masks.json已逐文件验证所有固定帧的可见资产、native_actor_alpha、unoccluded_asset_alpha、edit_envelope。背景诊断应排除同曝光全部组这些区域的并集，保守缩放与膨胀；并集之外仍不能称绝对正确背景。\n\nreview_clusters.json覆盖全部val/test，同一源窗口六相机归为同块，重叠窗口按共享曝光合并。块bootstrap仍仅条件于现有四场景，不代表跨场景总体泛化。\n\n现存step5000/8000/15000重放素材另见review_existing_stages.json；仅只读审计，没有加入主扫描、没有生成新pair，也没有读取测试候选分数。较短训练独立重新初始化，不必然是原训练轨迹的同前缀checkpoint；严格仅改变训练阶段的因果解释仍须控制渲染实现、相机和输入字节并验证实际质量排序。\n''')



def controlled_selection():
 """Freeze56 existing unedited views by camera/hash before any candidate scoring."""
 import math, statistics
 from PIL import ImageChops
 import yaml
 rows={s:{x['exposure_id']:x for x in readl(A/f'{s}.jsonl')} for s in ['val','test']}
 stage=R/'dataset/degraded/step5000/versions/replay_v1'
 alternates=readl(stage/'metadata/exposures.jsonl')
 groups={g['variant_group_id']:g for g in readl(stage/'metadata/groups.jsonl')}
 primary_groups={g['group_id']:g for g in readl(D/'metadata/groups.jsonl')}
 base=R/'splatad_pair/experiments/degraded_splatad_20261201'
 selected=[];pool_counts={}
 def norm(n):
  if isinstance(n,yaml.ScalarNode):return (n.tag,n.value)
  if isinstance(n,yaml.SequenceNode):return (n.tag,tuple(norm(x) for x in n.value))
  return (n.tag,tuple(sorted(((norm(k),norm(v)) for k,v in n.value),key=repr)))
 def child(n,k):return next(v for key,v in n.value if key.value==k)
 def differences(a,b,path=''):
  if norm(a)==norm(b):return []
  if isinstance(a,yaml.MappingNode) and isinstance(b,yaml.MappingNode):
   ad={repr(norm(k)):(k.value,v) for k,v in a.value};bd={repr(norm(k)):(k.value,v) for k,v in b.value};out=[]
   for k in sorted(set(ad)|set(bd)):
    if k not in ad or k not in bd:out.append(path+'.'+str((ad.get(k) or bd[k])[0]))
    else:out.extend(differences(ad[k][1],bd[k][1],path+'.'+str(ad[k][0])))
   return out
  return [path]
 config_evidence={}
 for split,rs in rows.items():
  candidates=[v for v in alternates if v['source_exposure_id'] in rs and not rs[v['source_exposure_id']]['edited']
   and rs[v['source_exposure_id']]['files']['input']['sha256']==rs[v['source_exposure_id']]['files']['target']['sha256']
   and v['files']['input']['sha256']==v['files']['target']['sha256']]
  by_scene=collections.defaultdict(list)
  for v in candidates:by_scene[v['scene']].append(v)
  pool_counts[split]={s:len(v) for s,v in by_scene.items()}
  for scene,pool in sorted(by_scene.items()):
   # Cover each available camera once, then next2 lowest deterministic hashes.
   chosen=[]
   order=lambda v:hashlib.sha256(('dh_tau_controlled_v1:'+v['source_exposure_id']).encode()).hexdigest()
   for cam in sorted({v['camera'] for v in pool}):chosen.append(min((v for v in pool if v['camera']==cam),key=order))
   remaining=sorted((v for v in pool if v not in chosen),key=order)
   chosen=(chosen+remaining)[:8];assert len(chosen)==8
   capture=read(base/f'captures/step5000/{scene}/native.json');assert capture['source_physical_registration_verified'] is True
   low_config=Path(capture['config']);training=read(low_config.parent/'training_provenance.json');source_config=Path(training['source_config'])
   assert sha(low_config)==capture['config_sha256'];assert sha(source_config)==training['source_config_sha256']
   lc=yaml.compose(low_config.read_text());sc=yaml.compose(source_config.read_text())
   diff=differences(sc,lc);assert set(diff)=={'.max_num_iterations','.output_dir','.save_only_latest_checkpoint','.steps_per_save'},(scene,diff)
   assert norm(child(child(sc,'pipeline'),'model'))==norm(child(child(lc,'pipeline'),'model'))
   assert norm(child(child(sc,'pipeline'),'datamanager'))==norm(child(child(lc,'pipeline'),'datamanager'))
   config_evidence[scene]={'low_config':str(low_config),'low_config_sha256':sha(low_config),'primary_source_config':str(source_config),
    'primary_source_config_sha256':sha(source_config),'all_config_differences':diff,'model_config_equal':True,'datamanager_config_equal':True,
    'capture_registration_record':str(base/f'captures/step5000/{scene}/native.json'),'capture_registration_record_sha256':sha(base/f'captures/step5000/{scene}/native.json'),
    'source_capture_sha256':capture['source_reference_captures_sha256'],'physical_registration_verified':True,
    'low_checkpoint_sha256':capture['checkpoint_sha256'],'low_step':capture['step'],
    'training_initialization':training.get('training_initialization'),'initialized_from_checkpoint':training.get('initialized_from_checkpoint'),
    'primary_source_max_iterations':training.get('source_max_num_iterations'),'same_exact_training_trajectory_prefix_verified':False}
   for v in chosen:
    src=rs[v['source_exposure_id']]
    for k in ['scene','camera','sample_data_token','timestamp_us']:assert src[k]==v[k]
    assert src['files']['gt']['sha256']==v['files']['gt']['sha256']
    primary_cps=[]
    for ref in v['groups']:
     lg=groups[ref['variant_group_id']];pg=primary_groups[ref['source_group_id']]
     assert lg['source_version']==D.name and sorted(lg['instance_tokens'])==sorted(pg['instance_tokens'])
     assert all(m['plan_sha256']==pg['members'][m['instance_token']]['plan_sha256'] and m['motion_sha256']==pg['members'][m['instance_token']]['motion_sha256'] for m in lg['members'])
     audit=read(D/pg['audit']);si=audit['recipe']['scene_identity']
     assert si['captures_sha256']==capture['source_reference_captures_sha256']
     assert si['config_sha256']==training['source_config_sha256']
     primary_cps.append(si['checkpoint_sha256'])
    files={k:{'path':str(stage/x['path']),'sha256':x['sha256']} for k,x in v['files'].items()}
    # Actual bytes for selected existing low/primary input+GT+target, all RGB.
    for collection in [files,{k:{'path':src['paths'][k],'sha256':x['sha256']} for k,x in src['files'].items()}]:
     for k in ['input','target','gt']:
      assert sha(collection[k]['path'])==collection[k]['sha256']
      with Image.open(collection[k]['path']) as im:im.load();assert im.mode=='RGB' and im.size==(1600,900)
    selected.append({'id':src['exposure_id'],'source_exposure_id':src['exposure_id'],'variant_pair_id':v['variant_pair_id'],
     'split':split,'scene':scene,'camera':v['camera'],'timestamp_us':v['timestamp_us'],'sample_data_token':v['sample_data_token'],
     'edited':False,'bbox':None,'stage_id':'step5000','render_version':'step5000/replay_v1',
     'paths':{k:x['path'] for k,x in files.items()},'files':files,
     'primary':{'render_version':D.name,'paths':src['paths'],'files':src['files'],'checkpoint_sha256':sorted(set(primary_cps))},
     'both_versions_input_equals_target':True,'same_gt_hash':True,'source_group_refs':v['groups']})
 assert len(selected)==56 and collections.Counter(x['split'] for x in selected)=={'val':32,'test':24}
 assert len({x['sample_data_token'] for x in selected})==56,'Repeated physical exposure in controlled selection'
 # Quality observation occurs after fixed ID selection; never excludes discordant views.
 observations=[]
 def rgb(path):
  with Image.open(path) as im:return im.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS)
 for x in selected:
  gt=rgb(x['paths']['gt']);low=rgb(x['paths']['input']);primary=rgb(x['primary']['paths']['input'])
  def mse(a,b):return sum((i%256)**2*n for i,n in enumerate(ImageChops.difference(a,b).histogram()))/(1024*576*3*255**2)
  ml=mse(low,gt);mp=mse(primary,gt)
  observations.append({'id':x['id'],'split':x['split'],'scene':x['scene'],'low_input_psnr':float(-10*math.log10(max(ml,1e-12))),
   'primary_input_psnr':float(-10*math.log10(max(mp,1e-12))),'low_input_mse':ml,'primary_input_mse':mp,'low_higher_mse':ml>mp})
 selected.sort(key=lambda x:(x['split'],x['scene'],x['camera'],x['id']))
 manifest=A/'controlled_manifest.jsonl';data=''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in selected)
 if manifest.exists():assert manifest.read_text()==data,'Never change controlled IDs after lock'
 else:manifest.write_text(data)
 tools=R/'splatad_pair/tools'
 renderer={
  'primary_renderers':[str(tools/'render_object_subsets_v8.py'),str(tools/'render_object_subsets_v9.py')],
  'low_renderer':str(tools/'render_degraded_subsets.py'),
  'common_native_adapter':str(R/'splatad_pair/native.py'),'common_native_adapter_sha256':sha(R/'splatad_pair/native.py'),
  'mechanism':'Both original and replay load native state via native.load_model(state,config.pipeline.model,saved_step) in eval mode. Unedited target=model.get_camera_outputs(camera)[rgb] before actor removal/insertion; both use uint8 clip(value*255+.5). Selected input bytes equal target bytes in both versions so editing path is irrelevant.',
  'registration_guard':'probe_degraded_native.assert_same_physical_captures compares camera pose/intrinsics/size/time/metadata, physical grouping and scene coordinate transform to source; selected per-scene saved records certify this.',
  'renderer_whole_file_hashes_equal':False,'reason':'Replay adds checkpoint binding, frozen subset/control validation, memory and publication handling; whole-file/compound hashes necessarily differ.',
  'current_code_hashes':{str(p):sha(p) for p in [tools/'render_object_subsets_v8.py',tools/'render_object_subsets_v9.py',tools/'render_degraded_subsets.py',tools/'probe_degraded_native.py']},
  'not_verified':'No same-checkpoint rerender numerical parity performed; exact original training RNG trajectory prefix is not demonstrated. Treat as matched-content reconstruction checkpoint comparison, not strict causal effect of iteration count alone.'}
 plan={'schema_version':1,'created_utc':NOW,'status':'frozen_existing_matched_content_diagnostic','count':56,'split_counts':{'val':32,'test':24},
  'per_scene':dict(collections.Counter(x['scene'] for x in selected)),'selection':'8 per available scene: lowest SHA256(dh_tau_controlled_v1:exposure_id) once per camera then lowest remaining hashes. No image quality or candidate scores used. Fixed source val/test membership preserved.',
  'candidate_pool_counts':pool_counts,'no_available_primary_test_scene':'scene-0637','manifest_sha256':sha(manifest),
  'controls':config_evidence,'renderer_equivalence_evidence':renderer,'grid':[50,100,175,250,350,500,750],
  'separation':'Supplement only; no change to main23380 grid/frames. Nominal primary outputs may be reused only with current complete identity/hash verification.',
  'selection_protocol':'If stagewise fixed policies reported, fit only matched32validation views with scene equal LPIPS, freeze before24matchedtest candidates. Do not use testGT to fit policies; per-view oracle remains posthoc.',
  'quality_order':'Compute input LPIPS/PSNR/SSIM per matchedview to verify actual quality; never infer ranking from training step. CPU PSNR audit saved separately and does not filter IDs.',
  'interpretation':'Controls support same content/camera/GT/model config with differing reconstruction checkpoint. Independent shortened training and absent same-checkpoint parity prevent a fully isolated causal iteration-stage claim.'}
 save('controlled_plan.json',plan)
 save('review_controlled_input_psnr.json',{'created_utc':NOW,'selection_precedes_quality_measurement':True,'manifest_sha256':sha(manifest),'rows':observations,
  'low_has_higher_mse_count':sum(x['low_higher_mse'] for x in observations),'total':56,
  'mean_low_psnr':float(statistics.mean([x['low_input_psnr'] for x in observations])),'mean_primary_psnr':float(statistics.mean([x['primary_input_psnr'] for x in observations])),
  'scope':'Input-only CPU1024x576LANCZOS PSNR; not Harmonizer candidate scores.'})
 print('controlled56 ready',{'low_higher_mse':sum(x['low_higher_mse'] for x in observations),'mean_psnr_low':float(statistics.mean([x['low_input_psnr'] for x in observations])),'mean_psnr_primary':float(statistics.mean([x['primary_input_psnr'] for x in observations]))},flush=True)

if __name__=='__main__':
 import sys
 if '--controlled' in sys.argv:controlled_selection()
 else:main()
