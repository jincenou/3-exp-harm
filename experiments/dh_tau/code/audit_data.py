"""Read-only audit of existing fixed manifests, quality provenance and temporal windows.
Writes exclusively beneath dh_tau/audit. Never creates or changes dataset images.
"""
from __future__ import annotations
import collections
import datetime
import hashlib
import json
from pathlib import Path

ROOT=Path('/mnt/ojc/workplace2')
OUT=ROOT/'dh_tau/audit'
DATA=ROOT/'dataset/new/versions/production_fd16d868f91f8388'
INDEX=ROOT/'dataset/new/indexes'
EXPECTED={
 'train':'2e4351477908e7b3aacab7ae3e63c8aba440b6ac8a8d6296830e3f6ba699a9bb',
 'val':'81f75f378022523136f8a732bcc5a2c4ff33d2fbeb0d674d77487d948e7e8fe1',
 'test':'5b3a485617803fc5b1477a177f9c97e7ae4275efb010bafe328cf936a93b33d0'}

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def readl(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def save(name,obj):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 data=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
 p.write_text(data)
def copy_fixed(src,dst):
 dst.parent.mkdir(parents=True,exist_ok=True)
 data=src.read_bytes()
 if dst.exists() and dst.read_bytes()!=data:raise ValueError(f'Existing frozen snapshot differs: {dst}')
 dst.write_bytes(data)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 now=datetime.datetime.now(datetime.timezone.utc).isoformat()
 logs=json.loads((ROOT/'dh_moe/audit/scene_logs.json').read_text())
 rows={};summ={}
 for split,expect in EXPECTED.items():
  p=ROOT/f'dh_moe/audit/{split}.jsonl'
  assert sha(p)==expect,(split,sha(p))
  rs=readl(p);rows[split]={r['exposure_id']:r for r in rs};assert len(rows[split])==len(rs)
  # Train is audited for split independence only, never copied into experiment inference input.
  if split!='train':copy_fixed(p,OUT/f'{split}.jsonl')
  missing=[]
  for r in rs:
   for role,path in r['paths'].items():
    assert Path(path).is_relative_to(DATA)
    assert Path(path)==DATA/r['files'][role]['path']
    if not Path(path).is_file():missing.append(path)
  assert not missing,missing[:5]
  summ[split]={'count':len(rs),'manifest_sha256':expect,'scenes':dict(collections.Counter(r['scene'] for r in rs)),
   'logs':sorted({logs[r['scene']] for r in rs}),'edited':sum(r['edited'] for r in rs),
   'all_four_paths_exist':True,'unique_exposure_ids':len(rows[split]),
   'file_hash_scope':'Stored hashes checked against release metadata for val/test; images not rehashed here. Existing dh_moe/audit/file_checks.json retained as original byte audit.'}
 overlaps={}
 for a,b in [('train','val'),('train','test'),('val','test')]:
  d={
   'scene':len({r['scene'] for r in rows[a].values()} & {r['scene'] for r in rows[b].values()}),
   'log':len(set(summ[a]['logs']) & set(summ[b]['logs'])),
   'gt_sha256':len({r['files']['gt']['sha256'] for r in rows[a].values()} & {r['files']['gt']['sha256'] for r in rows[b].values()})}
  assert not any(d.values());overlaps[a+'_'+b]=d
 release={r['exposure_id']:r for r in readl(DATA/'metadata/exposures.jsonl')}
 for split in ['val','test']:
  for eid,r in rows[split].items():
   ref=release[eid]
   for k in ['scene','camera','timestamp_us','sample_data_token','files','edited','instance_tokens']:assert ref[k]==r[k],(eid,k)
 groups={g['group_id']:g for g in readl(DATA/'metadata/groups.jsonl')}
 frames={r['group_id']:r for r in readl(INDEX/'frames.jsonl')}
 windows=readl(INDEX/'windows.jsonl')
 for gid,f in frames.items():
  assert gid in groups
  refs={v['exposure_id']:v for v in groups[gid]['views']}
  for v in f['camera_views']:
   assert v['exposure_id'] in refs
   ref=refs[v['exposure_id']]
   for k in ['camera','timestamp_us','sample_data_token']:assert ref[k]==v[k]
   for role in ['input','gt','target','mask']:
    assert v['files'][role]['sha256']==ref['files'][role]['sha256']
    assert Path(v['files'][role]['path'])==DATA/ref['files'][role]['path']
 # Freeze index evidence: indexes are outside the version and can change later.
 for name in ['frames.jsonl','windows.jsonl','sequences.jsonl']:
  copy_fixed(INDEX/name,OUT/'source_indexes'/name)
 seqs={'schema_version':1,'dataset_version':DATA.name,'created_utc':now,
  'source':str(INDEX/'windows.jsonl'),'source_sha256':sha(INDEX/'windows.jsonl'),
  'policy':'Use preserved fresh windows; split at any excluded exposure; same camera, ordered by true camera timestamps; minimum 5 frames. No cross-window stitching.',
  'history_offsets':[-1,-2,-3,-4], 'splits':{}}
 coverage={}
 for split in ['val','test']:
  seq=[]
  for w in windows:
   if w['length']<5:continue
   fs=[frames[g] for g in w['group_ids']]
   for camera in sorted({v['camera'] for f in fs for v in f['camera_views']}):
    segments=[];current=[]
    for f in fs:
     v=next((v for v in f['camera_views'] if v['camera']==camera),None)
     if v is None or v['exposure_id'] not in rows[split]:
      if current:segments.append(current)
      current=[];continue
     current.append((v,f))
    if current:segments.append(current)
    for n,part in enumerate(segments):
     if len(part)<5:continue
     part=sorted(part,key=lambda z:z[0]['timestamp_us'])
     ids=[v['exposure_id'] for v,f in part];ts=[v['timestamp_us'] for v,f in part]
     gaps=[b-a for a,b in zip(ts,ts[1:])]
     assert all(0<g<=200000 for g in gaps),(w['window_id'],gaps)
     assert len({rows[split][i]['scene'] for i in ids})==1
     original=[groups[f['group_id']]['temporal'] for v,f in part]
     seq.append({'sequence_id':w['window_id']+'_'+camera+(f'_part{n}' if len(segments)>1 else ''),
      'scene':w['scene'],'camera':camera,'frames':ids,'timestamp_us':ts,'time_gaps_us':gaps,
      'source_window_id':w['window_id'],'source_group_ids':[f['group_id'] for v,f in part],
      'segment_ids':sorted({x['segment_id'] for x in original}),
      'temporal_variant_ids':sorted({x['temporal_variant_id'] for x in original}),
      'instance_tokens':w['instance_tokens'],'dataset_version':DATA.name})
  seq.sort(key=lambda x:(x['scene'],x['camera'],x['timestamp_us'][0],x['sequence_id']))
  assert len({i for x in seq for i in x['frames'][4:]})==sum(len(x['frames'])-4 for x in seq),'Duplicate evaluated full-history exposure' 
  seqs['splits'][split]=seq
  coverage[split]={'sequences':len(seq),'windows':len({x['source_window_id'] for x in seq}),
   'frames':sum(len(x['frames']) for x in seq),'first_four_frames':len(seq)*4,
   'full_history_frames':sum(len(x['frames'])-4 for x in seq),'unique_all_exposures':len({i for x in seq for i in x['frames']}),'unique_full_history_exposures':len({i for x in seq for i in x['frames'][4:]}),'warmup_weighting':'Warmup output references may repeat across windows; aggregate per unique exposure, or report reference counts explicitly. Full-history exposure IDs are unique.','scenes':sorted({x['scene'] for x in seq}),
   'length_distribution':dict(collections.Counter(len(x['frames']) for x in seq))}
 seqs['coverage']=coverage;save('sequences.json',seqs)
 # Partial same-content checkpoint replay is present, but not a complete test quality stratum.
 degraded=ROOT/'dataset/degraded/step15000/versions/replay_v1'
 matched=[];stage_summary={'present':degraded.is_dir()}
 if degraded.is_dir():
  for name in ['stage.json','coverage.json','exposures.jsonl','groups.jsonl']:
   copy_fixed(degraded/'metadata'/name,OUT/'stage15000_snapshot'/name)
  ds=readl(OUT/'stage15000_snapshot/exposures.jsonl');dg=readl(OUT/'stage15000_snapshot/groups.jsonl')
  group_verified={}
  for g in dg:
   source=groups[g['source_group_id']]
   assert g['source_version']==DATA.name
   same_members=sorted(g['instance_tokens'])==sorted(source['instance_tokens'])
   same_plans=all(m['plan_sha256']==source['members'][m['instance_token']]['plan_sha256'] and m['motion_sha256']==source['members'][m['instance_token']]['motion_sha256'] for m in g['members'])
   src_a=json.loads((DATA/source['audit']).read_text())
   same_code=src_a['recipe']['scene_identity']['code_sha256']==g['render_identity']['code_sha256']
   group_verified[g['variant_group_id']]={'same_members':same_members,'same_asset_plan_and_motion_hashes':same_plans,
    'source_renderer_code_sha256':src_a['recipe']['scene_identity']['code_sha256'],
    'variant_renderer_code_sha256':g['render_identity']['code_sha256'],'renderer_code_hash_equal':same_code}
  for x in ds:
   base=release[x['source_exposure_id']]
   assert base['files']['gt']['sha256']==x['files']['gt']['sha256']
   for k in ['scene','camera','sample_data_token','timestamp_us']:assert base[k]==x[k]
   for role,v in x['files'].items():assert (degraded/v['path']).is_file()
   matched.append({'source_exposure_id':x['source_exposure_id'],'variant_pair_id':x['variant_pair_id'],
    'scene':x['scene'],'camera':x['camera'],'timestamp_us':x['timestamp_us'],
    'research_split':next((s for s in rows if x['source_exposure_id'] in rows[s]),None),
    'stage_id':x['stage_id'],'step':x['checkpoint']['step'],
    'gt_sha256':x['files']['gt']['sha256'],'source_input':str(DATA/base['files']['input']['path']),
    'variant_paths':{k:str(degraded/v['path']) for k,v in x['files'].items()},
    'group_checks':[group_verified[g['variant_group_id']] for g in x['groups']]})
  stage_summary={'present':True,'root':str(degraded),'frozen_rows':len(ds),'groups':len(dg),
   'scene_counts':dict(collections.Counter(x['scene'] for x in matched)),
   'fixed_manifest_overlap':dict(collections.Counter(x['research_split'] or 'excluded' for x in matched)),
   'same_exposure_gt_asset_plan_motion_pairs':sum(all(g['same_members'] and g['same_asset_plan_and_motion_hashes'] for g in x['group_checks']) for x in matched),
   'strict_stage_only_verified_pairs':0,
   'reason_strict_stage_only_unverified':'Renderer code hashes differ between source and replay; full equivalence outside checkpoint substitution has not been established. No test rows are present in this frozen snapshot.',
   'publication_coverage':json.loads((OUT/'stage15000_snapshot/coverage.json').read_text())}
 save('matched_stage_pairs.json',{'schema_version':1,'created_utc':now,'summary':stage_summary,'pairs':matched})
 quality={'schema_version':1,'created_utc':now,'status':'unavailable','inference_known':False,
  'reason':'Fixed val/test contains one production rendering version without verified quality labels or reconstruction training-stage strata. Partial step15000 replay has no test overlap and renderer code equivalence is unverified.',
  'assignments':{'val':{},'test':{}},'strict_same_content_cross_quality_pairs':0,
  'matched_stage_diagnostic':stage_summary,
  'excluded_as_quality_labels':['edited','camera','day/night','object count','old versus new publication'],
  'offline_diagnostic_allowed':'Input-to-GT LPIPS groups defined using validation thresholds only; these require GT and are not deployable quality labels.',
  'evidence':[str(DATA/'metadata/groups.jsonl'),str(DATA/'metadata/quality_policy.json'),str(degraded/'metadata/stage.json'),str(ROOT/'dataset/old/README.md')]}
 save('quality_groups.json',quality)
 history={'scope':[str(ROOT/'diffusion_harmonizer'),str(ROOT/'dh_moe/research'),str(ROOT/'dh_moe/audit'),str(ROOT/'dataset')],
  'findings':[
   {'path':str(ROOT/'diffusion_harmonizer/README.md'),'result':'Existing original inference compares temporal/non-temporal modes at fixed timestep 250.'},
   {'path':str(ROOT/'diffusion_harmonizer/official/src/onnx_export/README.md'),'result':'Export example uses timestep 400; no matched fixed-grid experiment results found and compiled export is not this pkl inference protocol.'},
   {'path':str(ROOT/'dh_moe/research/metadata_counts.json'),'result':'Temporal counts reproduced from current fixed manifests and source windows.'}],
  'conclusion':'No reusable pkl val/test timestep sweep located in inspected experiment sources. Keep predeclared 50,100,175,250,350,500,750 grid.'}
 save('history_search.json',history)
 audit={'schema_version':1,'created_utc':now,'fixed_dataset_root':str(DATA),'manifests':summ,'cross_split_overlap':overlaps,
  'release_metadata_join_verified':True,'temporal_coverage':coverage,'quality_groups_status':'unavailable',
  'files':{str(p):sha(p) for p in [DATA/'metadata/exposures.jsonl',DATA/'metadata/groups.jsonl',INDEX/'frames.jsonl',INDEX/'windows.jsonl',INDEX/'sequences.jsonl',ROOT/'dh_moe/audit/file_checks.json',ROOT/'dh_moe/audit/scene_logs.json']}}
 save('data_audit.json',audit)
 note=f'''# 固定数据、质量来源与时序覆盖审计\n\n审计时间：{now}。只读原数据；新清单保存在本目录。\n\n固定 val 1,705 帧、4 场景、3 log；test 1,635 帧、4 场景、4 log。三个研究集合的清单 SHA256 与交接一致，scene、log、GT SHA256 跨集合重叠均为 0。所有四类路径存在；val/test 的身份、时间戳、GT、input、target、mask 哈希字段逐条与固定发布元数据一致。本脚本没有重新对全部图片计算字节哈希，既有完整文件校验见 `dh_moe/audit/file_checks.json`。\n\n时序索引实际位于 `dataset/new/indexes/`，不是版本根目录；已复制其快照并校验所有相机引用与固定版本一致。按既有窗口、同相机、真实曝光时间生成 `sequences.json`，不跨窗口拼接。val：102 片段、576 帧，其中第五帧以后 168 帧，覆盖 3 场景；test：48 片段、270 帧，其中第五帧以后 78 帧，覆盖 4 场景。前四帧分别为 408 与 192 帧。采样时间不是严格固定 FPS。\n\n主实验没有可可靠使用的质量分组：编辑状态、相机、对象数量、昼夜不视为重建质量。原版与新版资产、构造流程不同，也不作为高低质量组。历史检索未发现可复用的同协议固定时间步完整扫描，保留初始七点网格。\n\n新发现 `dataset/degraded/step15000/versions/replay_v1` 已有 3 组、18 帧，均为 scene-0002。18 帧可核对同曝光、同 GT、同成员、同资产 plan 与 motion hash；其中 12 帧落在固定 val，0 帧落在 test，另 6 帧被既有研究清单排除。该目录的覆盖记录为 3/2925 组完成；本实验不触发重渲染、不扩大固定清单。源渲染与重放渲染的 code SHA256 不同，尚未证明除 checkpoint 外的渲染实现等价，因此严格“只改变训练阶段”的已验证跨质量对数量记为 0，不能写成不存在任何匹配素材。元数据与匹配记录已冻结在 `stage15000_snapshot/` 和 `matched_stage_pairs.json`。\n\n可以另做基于 input→GT LPIPS 的验证集分位分组诊断，但该分组需要真实目标，不是可部署选择器。当前主结论应优先比较默认 250、验证选出的全局固定值和逐帧 GT 最优上限；不把缺乏证据的质量标签补成主表。\n'''
 (OUT/'数据与质量来源审计.md').write_text(note)
 print(json.dumps({'manifests':{s:x['count'] for s,x in summ.items()},'temporal':coverage,'stage':stage_summary},ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
