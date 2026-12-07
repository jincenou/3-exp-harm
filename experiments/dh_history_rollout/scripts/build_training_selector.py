#!/usr/bin/env python3
"""Build reviewable candidate decisions; this script never starts training."""
import collections, hashlib, json, pathlib
from audit_data import read_jsonl, sha, dump
B=pathlib.Path('/mnt/ojc/workplace2');O=B/'dh_history_rollout/audit';inv=json.load(open(O/'training_inventory.json'));scene_log={r['name']:r['log_token'] for r in json.load(open('/mnt/public_data/nuScenes/v1.0-trainval/scene.json'))}
frozen=inv['frozen_split_sources'];train_scenes=set(frozen['train']['scenes']);heldlogs=set(frozen['val']['logs'])|set(frozen['test']['logs']);sourceval_logs=set()
for src in inv['sources'].values():
    if 'source_holdout' in src['scenes_by_research_use']:sourceval_logs.update(scene_log[s] for s in src['scenes_by_research_use']['source_holdout'])
newroot=(B/'dataset/new/current').resolve();new=read_jsonl(newroot/'metadata/exposures.jsonl');newids={r['exposure_id'] for r in new};oldsource={r['exposure_id']:r for r in read_jsonl(B/'dataset/new/versions/production_fd16d868f91f8388/metadata/exposures.jsonl')};rows=[];summary=collections.Counter();exactsets={}
for name in ['new','next50','degraded_5000','old']:
    root=pathlib.Path(inv['sources'][name]['resolved_root']);manifest=root/'metadata/exposures.jsonl';sourcehash=sha(manifest);rr=read_jsonl(manifest);exactsets[name]=set()
    for r in rr:
        low=name=='degraded_5000';sid=r['source_exposure_id'] if low else r['exposure_id'];rid=r['variant_pair_id'] if low else sid;scene=r['scene'];log=scene_log[scene];qok=not low or sid in newids
        if log in frozen['test']['logs']:decision='exclude_research_test_log'
        elif log in frozen['val']['logs']:decision='exclude_research_val_log'
        elif not qok:decision='exclude_current_quality_prune'
        elif name=='old' and (r['split']!='train' or log in sourceval_logs):decision='exclude_source_holdout_log'
        elif name=='old':decision='optional_old_source_requires_selected_window_QA'
        elif scene in train_scenes:decision='main_pool_candidate_train_scene'
        elif r['split']!='train' or log in sourceval_logs:decision='exclude_source_holdout_log'
        else:decision='expanded_pool_candidate_new_scene'
        # Same physical exposure may have multiple legitimate rendering/edit variants.
        hashes={k:v['sha256'] for k,v in r['files'].items()};exact=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest();exactsets[name].add(exact)
        editinfo=oldsource.get(sid,r) if low else r;step=5000 if low else None
        a={'source':name,'resolved_root':str(root),'manifest_sha256':sourcehash,'variant_id':name+':'+rid,'source_exposure_id':sid,'physical_exposure_key':r['sample_data_token'],'scene':scene,'log_token':log,'camera':r['camera'],'timestamp_us':r['timestamp_us'],'release_split':r['split'],'research_split':'test' if log in frozen['test']['logs'] else 'val' if log in frozen['val']['logs'] else 'train' if scene in train_scenes else 'unassigned_extension','quality_allowed':qok,'quality_policy':'current published new/next50; inherit source_exposure_id quality pruning for 5k; old requires additional selected-window QA','supervision':'gt','source_gt_sha256':hashes['gt'],'source_reconstruction_step':step,'source_stage_note':'5k explicit checkpoint.step' if low else 'source full reconstruction; audit selected window checkpoint before B','instance_tokens':editinfo.get('instance_tokens',[]),'visible_edit_present':hashes['input']!=hashes['target'],'paths':{k:str(root/v['path']) for k,v in r['files'].items()},'file_sha256':hashes,'same_input_gt_key':hashlib.sha256((hashes['input']+hashes['gt']).encode()).hexdigest(),'same_all_four_files_key':exact,'decision':decision,'temporal_status':'not yet selected; require official-next, fixed-renderer and fixed-asset audit','B1_B2_shared_sampler_required':True}
        rows.append(a);summary[(name,decision)]+=1
# Main default pool stays on existing training scenes; extension is explicit and reviewable.
with open(O/'training_candidate_frames.jsonl','w') as f:
    for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
main=[r for r in rows if r['decision']=='main_pool_candidate_train_scene'];expanded=[r for r in rows if r['decision'] in ['main_pool_candidate_train_scene','expanded_pool_candidate_new_scene']]
result={'status':'reviewable_candidates_only_no_training','rows':len(rows),'manifest_sha256':sha(O/'training_candidate_frames.jsonl'),'counts':[{'source':n,'decision':d,'rows':c} for (n,d),c in sorted(summary.items())],'main_candidate_rows':len(main),'main_unique_physical_exposures':len({r['physical_exposure_key'] for r in main}),'main_scenes':len({r['scene'] for r in main}),'main_logs':len({r['log_token'] for r in main}),'expanded_candidate_rows':len(expanded),'expanded_unique_physical_exposures':len({r['physical_exposure_key'] for r in expanded}),'expanded_scenes':len({r['scene'] for r in expanded}),'expanded_logs':len({r['log_token'] for r in expanded}),'identical_all_four_file_hash_sets':[{ 'a':a,'b':b,'count':len(exactsets[a]&exactsets[b])} for a,b in [('new','old'),('new','next50'),('old','next50'),('new','degraded_5000')]],'meaning':'All-four key includes input, target, GT and mask hash metadata. Same physical token with different input/stage/edit remains a valid condition variant, not an independent exposure. Candidate counts do not certify temporal/visual training eligibility.'}
dump(O/'training_selector_summary.json',result);inv['candidate_selector']=result;inv['remaining_checks']=[x for x in inv['remaining_checks'] if not x.startswith('New STORM')]+[x for x in inv['remaining_checks'] if x.startswith('New STORM')];dump(O/'training_inventory.json',inv);print(json.dumps(result,ensure_ascii=False))
