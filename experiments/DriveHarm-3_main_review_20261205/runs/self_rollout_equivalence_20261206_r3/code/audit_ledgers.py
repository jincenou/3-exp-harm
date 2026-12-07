"""Verify the fixed sampling budgets and rank assignments without training."""
from pathlib import Path
import collections
import datetime
import hashlib
import json

RUN=Path(__file__).resolve().parents[1]
DATA=Path('/mnt/ojc/workplace2/dh_history_rollout/b_experiment/data')

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

results={}
for branch,manifest_name,ledger_name,updates in [
    ('S1','single_frames.jsonl','ledger_single_seed20261203_steps10000_E32_v2',10000),
    ('B1_B2','windows_W9.jsonl','ledger_temporal_seed20261203_steps1500_E32_v2',1500),
]:
    manifest_path=DATA/manifest_name
    manifest=[json.loads(l) for l in manifest_path.open()]
    path=DATA/(ledger_name+'.jsonl')
    meta=json.loads((DATA/(ledger_name+'.meta.json')).read_text())
    assert sha(path)==meta['ledger_sha256']
    assert sha(manifest_path)==meta['manifest_sha256']
    assert meta['effective_batch']==32 and meta['updates']==updates
    all_stages=collections.Counter()
    all_history=0
    errors=[]
    batch=[]
    rows=0
    assignment_checks={str(world):{'accumulation':32//world,'updates_checked':0,
        'same_history_shape_each_microbatch_across_ranks':True,'samples_per_rank':0}
        for world in [8,4,2,1]}
    for i,line in enumerate(path.open()):
        e=json.loads(line)
        assert (e['update'],e['slot'])==divmod(i,32)
        assert 0<=e['index']<len(manifest)
        item=manifest[e['index']]
        assert item['stage']==e['stage']
        assert e['augmentation']=='fixed_bilinear_resize'
        assert 0<=e['rng_seed']<2**63
        if branch=='S1':assert not e['history_present']
        else:
            assert len(item['frames'])==9
            assert all(f['scene']==item['scene'] and f['camera']==item['camera'] and f['log_token']==item['log_token'] for f in item['frames'])
            assert all(b['timestamp_us']>a['timestamp_us'] for a,b in zip(item['frames'],item['frames'][1:]))
        all_stages[e['stage']]+=1
        all_history+=int(e['history_present'])
        rows+=1
        batch.append(e)
        if len(batch)==32:
            assert collections.Counter(x['stage'] for x in batch)=={5000:16,30000:16}
            assert sum(x['history_present'] for x in batch)==(0 if branch=='S1' else 16)
            for world in [8,4,2,1]:
                per_rank=[[x for x in batch if x['slot']%world==rank] for rank in range(world)]
                assert all(len(x)==32//world for x in per_rank)
                assert sorted(x['slot'] for rank in per_rank for x in rank)==list(range(32))
                same=all(len({rank[micro]['history_present'] for rank in per_rank})==1 for micro in range(32//world))
                assert same
                item_check=assignment_checks[str(world)]
                item_check['updates_checked']+=1
                item_check['samples_per_rank']+=32//world
            batch=[]
    assert not batch and rows==meta['samples']==updates*32
    assert all_history==meta['history_present_samples']
    assert {str(k):v for k,v in all_stages.items()}==meta['stage_counts']
    results[branch]={'status':'passed','ledger_path':str(path),'ledger_sha256':sha(path),
        'manifest_path':str(manifest_path),'manifest_sha256':sha(manifest_path),
        'updates':updates,'supervised_samples':rows,'stage_counts':dict(all_stages),
        'history_present_samples':all_history,'assignment_checks':assignment_checks,
        'B2_history_forward_samples_if_run_without_skip_optimization':rows*8 if branch=='B1_B2' else None,
        'shared_by_B1_B2':meta['shared_by_B1_B2']}

output={'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status':'passed_static_sampling_audit','results':results,
        'DDP_runtime_validated':False,'formal_training_started':False,
        'training_budget_changed':False,'scope':'Original sampling files only; confirms assignment semantics, not distributed numerical equivalence or resource feasibility.'}
(RUN/'ledger_audit.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(output,ensure_ascii=False,indent=2))
