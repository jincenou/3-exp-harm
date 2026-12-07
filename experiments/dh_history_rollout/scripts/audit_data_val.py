#!/usr/bin/env python3
"""Freeze genuinely adjacent short validation chains, preserving acceptance and provenance."""
import collections, concurrent.futures, json, pathlib
from audit_data import sha, dump, read_jsonl, image_info
B=pathlib.Path('/mnt/ojc/workplace2'); OUT=B/'dh_history_rollout/audit'; OLD=B/'dataset/new/versions/production_fd16d868f91f8388'; CUR=(B/'dataset/new/current').resolve(); LOW=B/'dataset/degraded/step5000/versions/replay_v1'
cont=json.load(open(OUT/'data_val_continuity_audit.json'));old={r['exposure_id']:r for r in read_jsonl(B/'dh_moe/audit/val.jsonl')};current={r['exposure_id']:r for r in read_jsonl(CUR/'metadata/exposures.jsonl')}
chains={}
for s in cont['all_val_adjacent_chains_ge5']:
    if s['camera']=='CAM_FRONT' and s['length']>=20 and (s['scene'] not in chains or s['length']>chains[s['scene']]['length']):chains[s['scene']]=s
ids={e for s in chains.values() for e in s['exposure_ids']}; eg=collections.defaultdict(list)
for g in read_jsonl(CUR/'metadata/groups.jsonl'):
    for v in g['views']:
        if v['exposure_id'] in ids:eg[v['exposure_id']].append(g)
stage={r['source_exposure_id']:r for r in read_jsonl(LOW/'metadata/exposures.jsonl') if r['source_exposure_id'] in ids};scene_logs=json.load(open(B/'dh_moe/audit/scene_logs.json'))
zero=B/'dataset/long_sequence_demos/versions/v1/masks/zero.png';zero_sha=sha(zero); assert image_info(zero)['extrema']==(0,0)
files={str(zero):zero_sha};plans={};records={};details=[];full_rows=[];matched_rows=[]

def inspect(eid):
    if eid not in current:return None
    r=old[eid];c=current[eid]
    for role in ['input','target','gt','mask']:assert r['files'][role]['sha256']==c['files'][role]['sha256']
    l=stage[eid];validgroups=[g for g in eg[eid] if g['group_id'] in {q['source_group_id'] for q in l['groups']}];assert validgroups,eid
    g=sorted(validgroups,key=lambda x:x['group_id'])[0];pair=next(q for q in l['groups'] if q['source_group_id']==g['group_id']);gp=LOW/f"metadata/group_records/{pair['variant_group_id']}.json";lg=json.load(open(gp));lv=next(x for x in lg['views'] if x['source_exposure_id']==eid)
    assert lg['state']=='saved' and all(lg['checks'].values());assert lg['render_identity']['checkpoint_step']==5000
    assert lv['files']=={k:lv['files'][k] for k in lv['files']}
    for role in ['input','target','gt','mask']:assert lv['files'][role]['sha256']==l['files'][role]['sha256']
    assert l['files']['gt']['sha256']==r['files']['gt']['sha256'];assert lg['instance_tokens']==g['instance_tokens']
    ap=CUR/g['audit']; assert sha(ap)==g['audit_sha256'];au=json.load(open(ap));ident=au['recipe']['scene_identity']
    evidence=json.load(open(CUR/f"metadata/evidence/{r['scene']}.json"));assert evidence['checkpoint_sha256']==ident['checkpoint_sha256'];assert 'step-000030000' in evidence['checkpoint']
    binding={}
    for token,m in g['members'].items():
        pp=CUR/m['plan'];assert sha(pp)==m['plan_sha256'];p=json.load(open(pp));plans[str(pp)]=m['plan_sha256']
        assert token==p['instance_token']; lm=next(x for x in lg['members'] if x['instance_token']==token);assert lm['plan_sha256']==m['plan_sha256'] and lm['asset_id']==p['asset_id']
        pr=next(x for x in p['rows'] if x['sample_data_token']==r['sample_data_token']);assert pr['timestamp_us']==r['timestamp_us']
        binding[token]={k:p.get(k) for k in ['asset','asset_id','uniform_scale','geometry_basis','initial_box_from_asset','native_dimensions_wlh']}
    return {'row':r,'group':g,'low':l,'low_group':lg,'low_view':lv,'high_identity':ident,'high_checkpoint_path':evidence['checkpoint'],'bindings':binding,'audit_path':str(ap),'audit_sha256':g['audit_sha256'],'low_group_path':str(gp),'low_group_sha256':sha(gp)}


def make_rows(rec_list,sid,step,edit,window_bindings):
    out=[];last_members=None
    for i,z in enumerate(rec_list):
        r=z['row'];g=z['group'];lr=z['low'];lv=z['low_view'];members=g['instance_tokens']
        if step==5000:
            root=LOW; f=lv['files'];cp=lr['checkpoint']['path'];csha=lr['checkpoint']['checkpoint_sha256'];pipeline=z['low_group']['render_identity'];masks={k:v for k,v in f.items() if k not in ['input','target','gt']}
        else:
            root=OLD;f=r['files'];cp=z['high_checkpoint_path'];csha=z['high_identity']['checkpoint_sha256'];pipeline=z['high_identity'];masks=dict(g.get('auxiliary_masks',{}).get(r['camera'],{}));masks['mask']=f['mask']
        paths={k:str(root/f[k]['path']) for k in ['input','target','gt']};hs={k:f[k]['sha256'] for k in ['input','target','gt']};mp={};mh={}
        if edit=='none':
            paths['input']=paths['target'];hs['input']=hs['target'];mp={'alpha':str(zero),'edit_support':str(zero)};mh={k:zero_sha for k in mp}
        else:
            for name,v in masks.items():
                role='alpha' if name=='mask' else name
                if role.startswith('instance_'):
                    idx=int(role.split('_')[1]);role='instance_'+members[idx]+'_alpha'
                mp[role]=str(root/v['path']);mh[role]=v['sha256']
        paths['masks']=mp;hs['masks']=mh
        for k in ['input','target','gt']:files[paths[k]]=hs[k]
        for k in mp:files[mp[k]]=mh[k]
        events=[]
        if last_members is not None and members!=last_members:events=[{'type':'source_membership_changed','entered':sorted(set(members)-set(last_members)),'exited':sorted(set(last_members)-set(members)),'interpretation':'source schedule change; not independently certified physical entry/exit'}]
        last_members=members
        a={'sequence_id':sid,'condition_id':f'{sid}__step{step}__{edit}','frame_index':i,'scene':r['scene'],'log_token':scene_logs[r['scene']],'camera':r['camera'],'sample_data_token':r['sample_data_token'],'timestamp_us':r['timestamp_us'],'research_split':'val','reconstruction_step':step,'edit_mode':edit,'checkpoint_path':cp,'checkpoint_sha256':csha,'width':1600,'height':900,'gap_before':'sequence_start' if i==0 else 'adjacent_sample_data_next','paths':paths,'file_sha256':hs,'active_instance_tokens':members if edit=='multi' else [],'inserted_count':len(members) if edit=='multi' else 0,'asset_bindings':window_bindings if edit=='multi' else {},'events':events if edit=='multi' else [],'source_frame_events':events,'source_exposure_id':r['exposure_id'],'source_group_id':g['group_id'],'source_render_identity':pipeline,'source_acceptance_version':str(CUR),'source_data_version':str(root),'source_audit_path':z['audit_path'],'source_audit_sha256':z['audit_sha256'],'low_group_record_path':z['low_group_path'],'low_group_record_sha256':z['low_group_sha256'],'scope':'short_validation_diagnostic_only','data_version':'accepted_short_val_20261202'}
        a.update(paths);out.append(a)
    return out

for scene,s in sorted(chains.items()):
    allrec=[inspect(e) for e in s['exposure_ids']];segments=[];currentseg=[]
    for z in allrec:
        if z is None:
            if currentseg:segments.append(currentseg);currentseg=[]
        else:currentseg.append(z)
    if currentseg:segments.append(currentseg)
    rec=max(segments,key=len);bindings={}
    for z in rec:
        for token,b in z['bindings'].items():
            if token in bindings:assert bindings[token]==b,(scene,token,'binding_change')
            bindings[token]=b
    assert len({json.dumps(z['low_group']['render_identity'],sort_keys=True) for z in rec})==1
    # A code/config/checkpoint change is an explicit sequence boundary.
    stable=[]
    for z in rec:
        if not stable or stable[-1][-1]['high_identity']!=z['high_identity']:stable.append([])
        stable[-1].append(z)
    matched=max(stable,key=len);baseid=f"{scene}_CAM_FRONT_{rec[0]['row']['timestamp_us']}_{rec[-1]['row']['timestamp_us']}_shortval"
    matchid=f"{scene}_CAM_FRONT_{matched[0]['row']['timestamp_us']}_{matched[-1]['row']['timestamp_us']}_shortval_matched"
    for edit in ['none','multi']:full_rows.extend(make_rows(rec,baseid,5000,edit,bindings))
    for step in [5000,30000]:
        for edit in ['none','multi']:matched_rows.extend(make_rows(matched,matchid,step,edit,bindings))
    details.append({'scene':scene,'log_token':scene_logs[scene],'raw_adjacent_length':s['length'],'excluded_current_quality_positions':[i for i,z in enumerate(allrec) if z is None],'accepted_low_length':len(rec),'accepted_low_duration_seconds':(rec[-1]['row']['timestamp_us']-rec[0]['row']['timestamp_us'])/1e6,'accepted_matched_length':len(matched),'accepted_matched_duration_seconds':(matched[-1]['row']['timestamp_us']-matched[0]['row']['timestamp_us'])/1e6,'high_pipeline_segment_lengths':[len(x) for x in stable],'fixed_asset_bindings_and_scale':True,'membership_combinations':len({tuple(z['group']['instance_tokens']) for z in rec}),'accepted_low_sequence_id':baseid,'matched_sequence_id':matchid,'source_low_render_identity':rec[0]['low_group']['render_identity'],'source_high_render_identity':matched[0]['high_identity'],'source_exposure_ids':[z['row']['exposure_id'] for z in rec],'matched_exposure_ids':[z['row']['exposure_id'] for z in matched]})

def check(item):
    p,h=item;assert sha(p)==h,p;info=image_info(p);assert info['size']==[1600,900],p
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:list(ex.map(check,files.items()))
for name,rows in [('data_val_short5k_frames.jsonl',full_rows),('data_val_matched_frames.jsonl',matched_rows)]:
    with open(OUT/name,'w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
result={'status':'passed_short_diagnostic_only','selection_rule':'Before observing model results, longest official-next CAM_FRONT chain per eligible validation scene; remove every exposure absent from current quality-pruned publication and split there. Use longest remaining run for 5k; additionally split at 30k source render identity change and retain longest segment for paired 5k/30k. No synthetic frames or gap-bridging.','current_acceptance_version':str(CUR),'current_acceptance_exposures_sha256':sha(CUR/'metadata/exposures.jsonl'),'frozen_research_val_sha256':sha(B/'dh_moe/audit/val.jsonl'),'continuity_audit_sha256':sha(OUT/'data_val_continuity_audit.json'),'source_5k_exposures_sha256':sha(LOW/'metadata/exposures.jsonl'),'selected_scene_count':len(details),'selected_log_count':len({s['log_token'] for s in details}),'full_short5k_condition_rows':len(full_rows),'matched_condition_rows':len(matched_rows),'files_fully_rehashed_and_decoded':len(files),'plan_files_rehashed':len(plans),'sequences':details,'limitations':['Durations about 1.3–2.3 seconds; not a long-validation dataset.','scene-0002 has source membership-schedule changes. Its edited condition cannot by itself identify feedback degradation; none condition removes this editing confound.','5k and 30k renderer code SHAs differ; within each condition the renderer is fixed. Stage comparisons remain descriptive.','Source instance masks describe Gaussian contributions, not GT semantic segmentation. No generated edit_support is fabricated; available edit_envelope and alpha may be unioned at evaluation time.','The older 5–7-frame strict index predates current quality-prune filtering; use these accepted candidate indexes for new runs.'],'outputs':{name:sha(OUT/name) for name in ['data_val_short5k_frames.jsonl','data_val_matched_frames.jsonl']}}
dump(OUT/'data_val_diagnostic_audit.json',result);print(json.dumps({'status':result['status'],'sequences':details,'rows':len(full_rows),'matched_rows':len(matched_rows)},ensure_ascii=False))
