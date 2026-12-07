#!/usr/bin/env python3
"""Inventory accepted training sources and overlap without modifying source releases."""
import collections, itertools, json, pathlib, sys
from datetime import datetime,timezone
from audit_data import sha, read_jsonl, dump, table_subset, image_info
B=pathlib.Path('/mnt/ojc/workplace2');OUT=B/'dh_history_rollout/audit';NUS=pathlib.Path('/mnt/public_data/nuScenes/v1.0-trainval')
scenes=json.load(open(NUS/'scene.json'));log_for_scene={r['name']:r['log_token'] for r in scenes}
frozen={s:read_jsonl(B/f'dh_moe/audit/{s}.jsonl') for s in ['train','val','test']}
frozen_scenes={s:{r['scene'] for r in rr} for s,rr in frozen.items()};frozen_logs={s:{log_for_scene[r['scene']] for r in rr} for s,rr in frozen.items()}
frozen_gt={s:{r['files']['gt']['sha256'] for r in rr} for s,rr in frozen.items()}
allrows={};root_for={};results={};source_hashes={}

def classify(r):
    sc=r['scene'];lg=log_for_scene.get(sc)
    for s in ['test','val']:
        if sc in frozen_scenes[s] or lg in frozen_logs[s]:return 'heldout_'+s
    if sc in frozen_scenes['train']:return 'frozen_train'
    if r['split']!='train':return 'source_holdout'
    return 'prospective_train_extension'


def compact(r,root,source):
    return {'id':r.get('exposure_id',r.get('variant_pair_id',r.get('sample_id'))),'scene':r['scene'],'log_token':log_for_scene.get(r['scene']),'split':r['split'],'token':r['sample_data_token'],'camera':r['camera'],'time':r['timestamp_us'],'instances':r.get('instance_tokens',[r['instance_token']] if 'instance_token' in r else []),'edited':r.get('edited'),'paths':{k:str(root/v['path']) for k,v in r['files'].items()} if 'files' in r else {k:str(root/v) for k,v in r['paths'].items()},'hashes':{k:v['sha256'] for k,v in r['files'].items()} if 'files' in r else r['sha256'],'source':source,'quality_allowed':True,'primary_supervision':'gt' if 'files' in r else r['primary_supervision']}


def summarize(name,rr,root,meta):
    allrows[name]=rr;root_for[name]=root
    for r in rr:r['research_use']=classify(r)
    paths=[p for r in rr for p in r['paths'].values()]; missing=[p for p in paths if not pathlib.Path(p).is_file()]
    size_samples={}
    for r in rr[::max(1,len(rr)//3)][:3]:
        if pathlib.Path(r['paths']['input']).is_file():size_samples[r['id']]=image_info(r['paths']['input'])
    physical={r['token'] for r in rr};variant={(r['token'],tuple(r['instances'])) for r in rr}
    result={'resolved_root':str(root),'rows':len(rr),'scenes':len({r['scene'] for r in rr}),'logs':len({r['log_token'] for r in rr}),'physical_exposures':len(physical),'exposure_instance_variants':len(variant),'source_split_counts':dict(collections.Counter(r['split'] for r in rr)),'research_use_counts':dict(collections.Counter(r['research_use'] for r in rr)),'research_use_quality_allowed_counts':dict(collections.Counter(r['research_use'] for r in rr if r['quality_allowed'])),'quality_rejected_rows':sum(not r['quality_allowed'] for r in rr),'edited_rows':sum(bool(r['edited']) for r in rr) if all(r['edited'] is not None for r in rr) else None,'scenes_by_research_use':{c:sorted({r['scene'] for r in rr if r['research_use']==c}) for c in sorted({r['research_use'] for r in rr})},'released_train_but_research_holdout_rows':sum(r['split']=='train' and r['research_use'] in ['heldout_val','heldout_test'] for r in rr),'released_train_but_research_holdout_scenes':sorted({r['scene'] for r in rr if r['split']=='train' and r['research_use'] in ['heldout_val','heldout_test']}),'primary_supervision_counts':dict(collections.Counter(r['primary_supervision'] for r in rr)),'all_referenced_image_paths_exist':not missing,'checked_image_references':len(paths),'missing_references':len(missing),'missing_examples':missing[:4],'decoded_sample_image_metadata':size_samples,'image_integrity_scope':'all referenced image paths exist checked; 3 source input images fully decoded; no full image rehash in training inventory','metadata':meta}
    results[name]=result

for name in ['new','old','next50']:
    root=(B/f'dataset/{name}/current').resolve();pubpath=root/'metadata/publication.json';manifest=root/'metadata/exposures.jsonl';rr=[compact(r,root,name) for r in read_jsonl(manifest)]
    source_hashes[str(manifest)]=sha(manifest);source_hashes[str(pubpath)]=sha(pubpath)
    summarize(name,rr,root,json.load(open(pubpath)))

newids={r['id'] for r in allrows['new']};newphysical={r['token'] for r in allrows['new']}
for step in [5000,8000,15000]:
    name=f'degraded_{step}';root=(B/f'dataset/degraded/step{step}/current').resolve();manifest=root/'metadata/exposures.jsonl';raw=read_jsonl(manifest);rr=[]
    for r in raw:
        q=compact(r,root,name);q['instances']=[];q['source_exposure_id']=r['source_exposure_id'];q['quality_allowed']=r['source_exposure_id'] in newids;q['step']=r['checkpoint']['step'];q['edited']=r['files']['input']['sha256']!=r['files']['target']['sha256'];rr.append(q)
    source_hashes[str(manifest)]=sha(manifest);meta=json.load(open(root/'metadata/coverage.json'));meta['quality_filter']='source_exposure_id present in new current quality-pruned manifest; source remains frozen fd16';summarize(name,rr,root,meta)

root=B/'dataset/long_sequence_demos/versions/v1';p=root/'manifest.jsonl';rr=[]
for r in read_jsonl(p):
    q={'exposure_id':f"{r['sequence_id']}:{r['frame_index']}:{r['reconstruction_step']}:{r['edit_mode']}",'scene':r['scene'],'split':r['research_split'],'sample_data_token':r['sample_data_token'],'camera':r['camera'],'timestamp_us':r['timestamp_us'],'instance_tokens':r['active_instance_tokens'],'files':{k:{'path':r['paths'][k],'sha256':r['file_sha256'][k]} for k in ['input','target','gt']},'edited':r['edit_mode']=='multi' and r['file_sha256']['input']!=r['file_sha256']['target']};rr.append(compact(q,root,'long_v1'))
source_hashes[str(p)]=sha(p);summarize('long_v1',rr,root,{'status':json.load(open(root/'audit.json'))['status'],'role':'long A test and training-domain qualitative; no test-to-train reassignment'})

# Leak and duplicate audit across all readable release manifests.
overlaps=[]
for a,b in itertools.combinations(allrows,2):
    x,y=allrows[a],allrows[b];tokens={r['token'] for r in x}&{r['token'] for r in y};inputgt={(r['hashes']['input'],r['hashes']['gt']) for r in x}&{(r['hashes']['input'],r['hashes']['gt']) for r in y};overlaps.append({'a':a,'b':b,'shared_scenes':len({r['scene'] for r in x}&{r['scene'] for r in y}),'shared_logs':len({r['log_token'] for r in x}&{r['log_token'] for r in y}),'shared_physical_exposures':len(tokens),'identical_input_gt_bytehash_pairs':len(inputgt)})
# Any source-official validation log is withheld for prospective joint training.
source_holdout_logs={r['log_token'] for rr in allrows.values() for r in rr if r['split'] in ['val','test']}
for name,rr in allrows.items():
    colliding=[r for r in rr if r['research_use']=='prospective_train_extension' and r['log_token'] in source_holdout_logs]
    results[name]['prospective_train_rows_with_other_source_holdout_log']=len(colliding)
    results[name]['prospective_train_rows_after_cross_source_log_holdout']=sum(r['research_use']=='prospective_train_extension' and r['quality_allowed'] and r['log_token'] not in source_holdout_logs for r in rr)

# True adjacency audit of source temporal indexes. A timestamp threshold alone is insufficient.
tokens={r['token'] for name,rr in allrows.items() if name in ['new','old','next50'] for r in rr};raw=table_subset(NUS/'sample_data.json',tokens);assert len(raw)==len(tokens)
for name in ['new','old','next50']:
    root=root_for[name];manifest=root/'metadata/temporal_sequences.json';seqs=json.load(open(manifest));source_hashes[str(manifest)]=sha(manifest);lookup={r['id']:r for r in allrows[name]};stats=collections.defaultdict(list);badpairs=0;totalpairs=0
    for seq in seqs['sequences']:
        last=None;segment=[]
        for eid in seq['exposure_ids']:
            r=lookup[eid]
            assert raw[r['token']]['timestamp']==r['time']
            boundary=False
            if last:
                totalpairs+=1;bad=raw[last['token']]['next']!=r['token'];badpairs+=bad;boundary=bad or r['research_use']!=last['research_use']
            if boundary and segment:stats[segment[0]['research_use']].append(len(segment));segment=[]
            segment.append(r);last=r
        if segment:stats[segment[0]['research_use']].append(len(segment))
    results[name]['temporal']={'published_segments':len(seqs['sequences']),'published_max_gap_us':seqs['max_gap_us'],'adjacent_pairs_checked':totalpairs,'nonadjacent_official_next_pairs':badpairs,'segment_scope':'existing track/instance/camera temporal indexes, split at every official next break; source render identity and asset scale still require per-window final validation','by_research_use':{c:{'segments':len(ll),'length_distribution':dict(collections.Counter(ll)),'max_length':max(ll),'min5_segments':sum(n>=5 for n in ll),'min9_segments':sum(n>=9 for n in ll),'min16_segments':sum(n>=16 for n in ll),'frames_in_min5_segments':sum(n for n in ll if n>=5)} for c,ll in stats.items()}}

legacy=[]  # STORM excluded by the user; no source probing.

result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'metadata_inventory_complete_for_listed_sources; B_training_not_started','source_hashes':source_hashes,'frozen_split_sources':{s:{'path':str(B/f'dh_moe/audit/{s}.jsonl'),'sha256':sha(B/f'dh_moe/audit/{s}.jsonl'),'scenes':sorted(frozen_scenes[s]),'logs':sorted(frozen_logs[s])} for s in frozen},'sources':results,'pairwise_overlaps':overlaps,'historical_STORM_provenance':legacy,'alias_roots':{str(B/n):str((B/n).resolve()) for n in ['harm_data_v2/multiobject_rebuild_v1','harm_data_v2/production','splatad_pair/dataset/current']},'recommendation':{'main_b_pool':'Use quality-pruned new current restricted to frozen research train, pair to valid 5k source_exposure_id. Choose temporal windows with official sample_data.next continuity and fixed renderer/assets. B1/B2 share exact same sequence sampler.','eligible_extension':'next50 and old SplatAD can be considered only after applying held-out scene/log filter and duplicate-aware scene sampling. Keep this an explicitly frozen expanded-pool protocol, shared by B1/B2.','keep_separate':['8k/15k pilot rows are validation-only diagnostic variants, not extra independent training data.','long_v1 three test scenes remain test; scene-1081 only 235 unique exposures, not a broad training set.','Historical versions and symlink aliases are not additional datasets.'],'training_state':'research_only_no_training_no_source_mutation'},'remaining_checks':['Before B, validate selected training windows renderer/checkpoint/asset binding and complete image integrity; current counts are candidate counts, not a fully frozen training manifest.','Potential expanded-pool learning benefit requires a controlled validation ablation; inventory alone cannot establish it.']}
dump(OUT/'training_inventory.json',result)
print(json.dumps({'sources':{k:{p:v for p,v in d.items() if p in ['rows','scenes','physical_exposures','research_use_counts','quality_rejected_rows','released_train_but_research_holdout_rows','prospective_train_rows_after_cross_source_log_holdout','all_referenced_image_paths_exist','temporal']} for k,d in results.items()},'overlaps':overlaps,'legacy_STORM':legacy},ensure_ascii=False),flush=True)
