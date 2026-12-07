"""Build immutable B training indexes and audit the longest existing held-out chains.

Does not render images, alter splits, or overwrite A's audits. Long-chain lengths
are availability upper bounds until renderer/asset/file provenance is checked.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'b_experiment'

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n'
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f'Refuse to replace frozen file: {path}')
    path.write_text(text)

def write_rows(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':'))+'\n' for r in data)
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f'Refuse to replace frozen file: {path}')
    path.write_text(text)

def prepare():
    candidates = rows(ROOT/'audit/training_candidate_frames.jsonl')
    accepted = [r for r in candidates if r['decision']=='main_pool_candidate_train_scene']
    high = {r['source_exposure_id']:r for r in accepted if r['source']=='new'}
    low = {r['source_exposure_id']:r for r in accepted if r['source']=='degraded_5000'}
    assert len(high)==len(low)==11500 and high.keys()==low.keys()
    inventory = json.loads((ROOT/'audit/training_inventory.json').read_text())
    held = set(inventory['frozen_split_sources']['val']['logs']) | set(inventory['frozen_split_sources']['test']['logs'])
    def frame(r, stage):
        assert r['quality_allowed'] and r['research_split']=='train' and r['log_token'] not in held
        return {k:r[k] for k in ['source_exposure_id','physical_exposure_key','scene','log_token','camera','timestamp_us','paths','file_sha256']} | {'stage':stage}
    single = [frame(r,stage) for mapping,stage in [(low,5000),(high,30000)] for _,r in sorted(mapping.items())]
    segments_path=ROOT/'audit/training_W9_segments.jsonl'
    audit=json.loads((ROOT/'audit/training_W9_audit.json').read_text())
    assert sha(segments_path)==audit['window_index_sha256']
    windows=[]
    for segment in rows(segments_path):
        if (segment['source'],segment['mode'],segment['scope'])!=('new','paired_5k30k','frozen_train_scenes'): continue
        for start in segment['valid_W9_start_indices']:
            selected=segment['frames'][start:start+9]
            assert len(selected)==9
            ident=f"{segment['segment_id']}:{start:03}"
            for mapping,stage in [(low,5000),(high,30000)]:
                ff=[frame(mapping[f['id']],stage) for f in selected]
                assert all(a['physical_exposure_key']==b['token'] and a['timestamp_us']==b['time'] for a,b in zip(ff,selected))
                assert len({(f['scene'],f['log_token'],f['camera']) for f in ff})==1
                for f in selected: assert high[f['id']]['file_sha256']['gt']==low[f['id']]['file_sha256']['gt']
                windows.append({'window_id':f'{ident}:step{stage}','physical_window_id':ident,'segment_id':segment['segment_id'],'start':start,'stage':stage,'scene':segment['scene'],'log_token':segment['log_token'],'camera':segment['camera'],'frames':ff,'provenance_signature_sha256':selected[0]['provenance_signature_sha256']})
    assert len(windows)==2696
    write_rows(OUT/'data/single_frames.jsonl',single)
    write_rows(OUT/'data/windows_W9.jsonl',windows)
    write(OUT/'audit/training_index.json',{'status':'index_built_from_verified_sources','source_sha256':{str(p):sha(p) for p in [ROOT/'audit/training_candidate_frames.jsonl',segments_path,ROOT/'audit/training_W9_files_audit.json']},'single_frame_conditions':len(single),'W9_conditions':len(windows),'W9_physical_windows':len(windows)//2,'W9_logs':len({w['log_token'] for w in windows}),'W9_scenes':len({w['scene'] for w in windows}),'index_sha256':{p.name:sha(p) for p in [OUT/'data/single_frames.jsonl',OUT/'data/windows_W9.jsonl']},'heldout_log_intersection':[],'formal_training_started':False})
    print(json.dumps({'single_frame_conditions':len(single),'W9_conditions':len(windows)}))

def ledger(seed, steps, effective_batch, single=False):
    manifest=OUT/'data'/('single_frames.jsonl' if single else 'windows_W9.jsonl')
    records=rows(manifest)
    groups=collections.defaultdict(lambda:collections.defaultdict(dict))
    for i,r in enumerate(records):
        key=r['physical_exposure_key'] if single else r['physical_window_id']
        variant=r['source_exposure_id'] if single else r['physical_window_id']
        variants=groups[r['log_token']][r['scene']].setdefault(key,{})
        variants.setdefault(variant,{})[r['stage']]=i
    for scenes in groups.values():
        for physicals in scenes.values():
            for variants in physicals.values():
                for stages in variants.values():
                    assert set(stages)=={5000,30000}, 'Unpaired reconstruction stages'
    rng=random.Random(seed)
    logs=sorted(groups)
    entries=[]
    assert effective_batch%8==0
    # E32 has homogeneous microbatches for either four or eight ranks.
    # First half of the global batch has history; second half has none.
    for update in range(steps):
        stages=[5000,30000]*(effective_batch//2)
        rng.shuffle(stages)
        for slot in range(effective_batch):
            log=rng.choice(logs); scene=rng.choice(sorted(groups[log])); physical=rng.choice(sorted(groups[log][scene])); stage=stages[slot]
            variants=groups[log][scene][physical]
            variant=rng.choice(sorted(variants))
            index=variants[variant][stage]
            entries.append({'update':update,'slot':slot,'index':index,'stage':stage,'history_present':not single and slot<effective_batch//2,'augmentation':'fixed_bilinear_resize','rng_seed':rng.randrange(2**31)})
    kind='single' if single else 'temporal'
    path=OUT/f'data/ledger_{kind}_seed{seed}_steps{steps}_E{effective_batch}_v2.jsonl'
    write_rows(path,entries)
    write(path.with_suffix('.meta.json'),{'version':2,'manifest_sha256':sha(manifest),'ledger_sha256':sha(path),'seed':seed,'updates':steps,'effective_batch':effective_batch,'samples':len(entries),'history_present_samples':sum(e['history_present'] for e in entries),'stage_counts':dict(collections.Counter(e['stage'] for e in entries)),'shared_by_B1_B2':not single,'unique_physical_identities':sum(len(physical) for scenes in groups.values() for physical in scenes.values()),'sampling':'uniform log; uniform scene within log; uniform physical identity; uniform available asset variant within identity; exactly half each reconstruction stage per update'})
    print(path)

def heldout_chains():
    from audit_data import table_subset
    scene_log={r['name']:r['log_token'] for r in json.loads(Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json').read_text())}
    inventory=json.loads((ROOT/'audit/training_inventory.json').read_text())
    val=set(inventory['frozen_split_sources']['val']['logs'])
    train=set(inventory['frozen_split_sources']['train']['logs'])
    test=set(inventory['frozen_split_sources']['test']['logs'])
    datasets={};tokens=set()
    for source in ['new','old','next50']:
        base=(ROOT.parent/'dataset'/source/'current').resolve()
        rr=rows(base/'metadata/exposures.jsonl')
        eligible=[r for r in rr if scene_log[r['scene']] not in train]
        datasets[source]=(base,eligible)
        tokens.update(r['sample_data_token'] for r in eligible)
    raw=table_subset(Path('/mnt/public_data/nuScenes/v1.0-trainval/sample_data.json'),tokens)
    assert len(raw)==len(tokens)
    summaries=[];chains=[]
    for source,(base,records) in datasets.items():
        by=collections.defaultdict(dict)
        for r in records:
            by[(r['scene'],r['camera'])].setdefault(r['sample_data_token'],r)
        for (scene,camera),mapping in sorted(by.items()):
            segments=[];current=[]
            for r in sorted(mapping.values(),key=lambda x:x['timestamp_us']):
                token=r['sample_data_token']; assert r['timestamp_us']==raw[token]['timestamp']
                if current and raw[current[-1]['sample_data_token']]['next']!=token:
                    segments.append(current);current=[]
                current.append(r)
            if current:segments.append(current)
            log=scene_log[scene];role='val' if log in val else 'existing_test' if log in test else 'outside_main_train'
            longest=max(segments,key=len)
            summaries.append({'source':source,'scene':scene,'log_token':log,'camera':camera,'research_role':role,'available_exposures':len(mapping),'max_true_next_chain':len(longest),'max_chain_seconds':(longest[-1]['timestamp_us']-longest[0]['timestamp_us'])/1e6})
            for seg in segments:
                if len(seg)>=100:
                    chains.append({'source':source,'root':str(base),'scene':scene,'camera':camera,'log_token':log,'role':role,'length':len(seg),'exposure_ids':[r['exposure_id'] for r in seg],'tokens':[r['sample_data_token'] for r in seg],'not_accepted_yet':'Only official next and timestamps verified; renderer identity, target consistency and selected image quality still required.'})
    summaries.sort(key=lambda r:(r['research_role'], -r['max_true_next_chain'],r['scene'],r['camera']))
    write(OUT/'audit/heldout_availability.json',{'status':'availability_upper_bound_only','raw_records_checked':len(raw),'summaries':summaries,'candidate_long_chains':chains,'no_split_changes':True,'source_manifest_sha256':{source:sha(base/'metadata/exposures.jsonl') for source,(base,_) in datasets.items()}})
    print(json.dumps({'long_candidates':len(chains),'by_role':{role:sorted([r for r in summaries if r['research_role']==role],key=lambda x:-x['max_true_next_chain'])[:6] for role in ['val','existing_test','outside_main_train']}},ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['index','ledger','heldout'])
    parser.add_argument('--seed',type=int,default=20261203)
    parser.add_argument('--steps',type=int,default=1500)
    parser.add_argument('--effective-batch',type=int,default=32)
    parser.add_argument('--single',action='store_true')
    args=parser.parse_args()
    if args.action=='index':prepare()
    elif args.action=='ledger':ledger(args.seed,args.steps,args.effective_batch,args.single)
    else:heldout_chains()
