#!/usr/bin/env python3
"""Count W=9 candidate rollouts with real adjacency and fixed source provenance."""
import collections,json,pathlib
from audit_data import sha, dump, read_jsonl, table_subset
B=pathlib.Path('/mnt/ojc/workplace2');O=B/'dh_history_rollout/audit';inv=json.load(open(O/'training_inventory.json'));W=9
logmap={r['name']:r['log_token'] for r in json.load(open('/mnt/public_data/nuScenes/v1.0-trainval/scene.json'))};train=set(inv['frozen_split_sources']['train']['scenes']);held={s:set(inv['frozen_split_sources'][s]['logs']) for s in ['val','test']}; lowroot=(B/'dataset/degraded/step5000/current').resolve();lowrows={r['source_exposure_id']:r for r in read_jsonl(lowroot/'metadata/exposures.jsonl')}
plan_cache={};audit_cache={};low_cache={};all_segments=[];result={};failures=[];tokens=set();datasets={}
for name in ['new','next50']:
    root=(B/f'dataset/{name}/current').resolve();rr={r['exposure_id']:r for r in read_jsonl(root/'metadata/exposures.jsonl')};groups=read_jsonl(root/'metadata/groups.jsonl');lookup=collections.defaultdict(list)
    for g in groups:
        for v in g['views']:lookup[v['exposure_id']].append(g)
    seqs=json.load(open(root/'metadata/temporal_sequences.json'))['sequences'];datasets[name]=(root,rr,lookup,seqs);tokens.update(r['sample_data_token'] for r in rr.values())
raw=table_subset(pathlib.Path('/mnt/public_data/nuScenes/v1.0-trainval/sample_data.json'),tokens)

def scope(r):
    log=logmap[r['scene']]
    if log in held['test'] or log in held['val']:return None
    if r['scene'] in train:return 'frozen_train_scenes'
    return 'prospective_train_extension' if r['split']=='train' else None


def provenance(root,r,gg,paired):
    choices=gg
    if paired:
        if r['exposure_id'] not in lowrows:return None
        lr=lowrows[r['exposure_id']];sourcegroups={q['source_group_id'] for q in lr['groups']};choices=[g for g in gg if g['group_id'] in sourcegroups]
        if not choices:return None
    g=sorted(choices,key=lambda x:x['group_id'])[0]
    ap=root/g['audit']
    if str(ap) not in audit_cache:
        assert sha(ap)==g['audit_sha256'];audit_cache[str(ap)]=json.load(open(ap))
    au=audit_cache[str(ap)];identity=au['recipe']['scene_identity'];bindings={}
    assert set(g['instance_tokens'])==set(r['instance_tokens'])
    for token,m in g['members'].items():
        pp=root/m['plan']
        if str(pp) not in plan_cache:
            assert sha(pp)==m['plan_sha256'];plan_cache[str(pp)]=json.load(open(pp))
        p=plan_cache[str(pp)]; assert p['instance_token']==token
        assert any(x['sample_data_token']==r['sample_data_token'] and x['timestamp_us']==r['timestamp_us'] for x in p['rows'])
        bindings[token]={k:p.get(k) for k in ['asset','asset_id','uniform_scale','geometry_basis','initial_box_from_asset','native_dimensions_wlh']}
    sig={'scene':r['scene'],'camera':r['camera'],'identity':identity,'bindings':bindings}
    low_id=None
    if paired:
        lr=lowrows[r['exposure_id']];pair=next(q for q in lr['groups'] if q['source_group_id']==g['group_id']);gid=pair['variant_group_id'];gp=lowroot/f'metadata/group_records/{gid}.json'
        if gid not in low_cache:low_cache[gid]=json.load(open(gp))
        lg=low_cache[gid]; assert lg['state']=='saved' and lg['render_identity']['checkpoint_step']==5000
        assert set(lg['instance_tokens'])==set(g['instance_tokens']);lv=next(v for v in lg['views'] if v['source_exposure_id']==r['exposure_id'])
        for role in ['input','target','gt','mask']:assert lv['files'][role]['sha256']==lr['files'][role]['sha256']
        assert lr['files']['gt']['sha256']==r['files']['gt']['sha256']
        for m in lg['members']: assert m['plan_sha256']==g['members'][m['instance_token']]['plan_sha256']
        sig['low_identity']=lg['render_identity'];low_id=lr['variant_pair_id']
    return json.dumps(sig,sort_keys=True),g['group_id'],low_id

for name,(root,rows,groups,seqs) in datasets.items():
    for mode in (['original','paired_5k30k'] if name=='new' else ['original']):
        paired=mode=='paired_5k30k';cuts=collections.Counter();segments=[]
        for seqno,seq in enumerate(seqs):
            seg=[];last=None;last_sig=None;lastscope=None
            for eid in seq['exposure_ids']:
                r=rows[eid];sp=scope(r)
                if not sp:
                    if seg:segments.append(seg);seg=[]
                    last=None;last_sig=None;lastscope=None;continue
                try:p=provenance(root,r,groups[eid],paired)
                except (AssertionError,KeyError,StopIteration,FileNotFoundError) as e:
                    failures.append({'source':name,'mode':mode,'exposure_id':eid,'error':str(e),'error_type':type(e).__name__});p=None
                if p is None:
                    if seg:segments.append(seg);seg=[]
                    cuts['missing_or_failed_provenance']+=1;last=None;last_sig=None;lastscope=None;continue
                sig,gid,lid=p
                badgap=last and raw[last['sample_data_token']]['next']!=r['sample_data_token'];badsig=last and last_sig!=sig;badscope=last and lastscope!=sp
                if badgap or badsig or badscope:
                    if seg:segments.append(seg);seg=[]
                    cuts['official_next_gap']+=bool(badgap);cuts['renderer_or_asset_change']+=bool(badsig);cuts['scope_change']+=bool(badscope)
                seg.append({'id':eid,'token':r['sample_data_token'],'time':r['timestamp_us'],'scene':r['scene'],'camera':r['camera'],'log_token':logmap[r['scene']],'scope':sp,'source_group_id':gid,'low_variant_pair_id':lid,'provenance_signature_sha256':__import__('hashlib').sha256(sig.encode()).hexdigest()});last=r;last_sig=sig;lastscope=sp
            if seg:segments.append(seg)
        summaries={}
        for sp in sorted({s[0]['scope'] for s in segments}):
            ss=[s for s in segments if s[0]['scope']==sp];usable=[s for s in ss if len(s)>=W]
            summaries[sp]={'all_contiguous_provenance_segments':len(ss),'max_length':max(map(len,ss)),'W':W,'eligible_segments':len(usable),'sliding_W9_windows':sum(len(s)-W+1 for s in usable),'eligible_scenes':len({s[0]['scene'] for s in usable}),'eligible_logs':len({s[0]['log_token'] for s in usable}),'eligible_scene_names':sorted({s[0]['scene'] for s in usable}),'eligible_frame_references':sum(len(s) for s in usable),'unique_eligible_exposures':len({r['token'] for s in usable for r in s}),'length_distribution':dict(collections.Counter(map(len,usable)))}
        result[name+'_'+mode]={'sources':str(root),'cuts':dict(cuts),'by_scope':summaries}
        for i,s in enumerate(segments):
            if len(s)>=W:all_segments.append({'source':name,'mode':mode,'segment_id':f'{name}_{mode}_{i:05d}','W':W,'scene':s[0]['scene'],'camera':s[0]['camera'],'log_token':s[0]['log_token'],'scope':s[0]['scope'],'length':len(s),'valid_W9_start_indices':list(range(len(s)-W+1)),'frames':s})
with open(O/'training_W9_segments.jsonl','w') as f:
    for s in all_segments:f.write(json.dumps(s,ensure_ascii=False)+'\n')
out={'status':'metadata_provenance_verified_candidate_windows','W':W,'burn_in':4,'self_conditioned_history_generation_frames':4,'supervised_current_frames':1,'selected_before_training_or_model_results':True,'results':result,'provenance_failure_count':len(failures),'provenance_failure_examples':failures[:20],'plan_files_rehashed':len(plan_cache),'audit_files_rehashed':len(audit_cache),'five_k_group_records_read':len(low_cache),'window_index_sha256':sha(O/'training_W9_segments.jsonl'),'invariants':['Original source temporal-track boundaries retained.','Every within-segment pair follows official sample_data.next; no gap bridging.','Fixed scene, camera, selected members, asset IDs/paths, scale/geometry and renderer checkpoint/code/config/captures SHA.','Only current new/next50 accepted exposures and groups; quality-rejected exposures break segments.','Paired5k additionally requires matching source group and GT hash, same plan SHA and constant 5k render identity.'],'limits':['Counts cover metadata-level integrity and existing image paths; selected training images still need final full decode/hash preflight.','W=9 is a candidate before GPU resource probing, not a launched training configuration.','Sliding windows share frames; independent counts are scenes/logs, not window count.','No long held-out validation is created by these training indexes.']}
dump(O/'training_W9_audit.json',out);inv=json.load(open(O/'training_inventory.json'));inv['W9_window_audit']=out;dump(O/'training_inventory.json',inv);print(json.dumps(out,ensure_ascii=False))
