"""Freeze disjoint environment splits and one exact common/branch sample schedule."""
import collections
import hashlib
import json
import random
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent
RUN=BASE/'runs/scene_20261206'
CODE=BASE/'harmonizer_scene'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(8<<20): h.update(block)
    return h.hexdigest()

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists() and path.read_text()!=data:
        raise RuntimeError('Refusing to overwrite frozen artifact: '+str(path))
    path.write_text(data)

def write_rows(path,rows):
    data=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for x in rows)
    if path.exists() and path.read_text()!=data:raise RuntimeError('Frozen manifest differs')
    path.write_text(data)

def main():
    labels_path=BASE/'runs/scene_type_512x288_20261205/versions/environment_conditions_v1/labels.json'
    labels={x['scene']:x for x in json.loads(labels_path.read_text())['scenes']}
    originals={s:list(map(json.loads,(Path('/mnt/ojc/workplace2/dh_scene/data')/(s+'.jsonl')).open())) for s in ('train','val','test')}
    wet_logs={x['log_token'] for x in originals['train'] if labels[x['scene']]['class_id']=='day_rain_wet'}
    wet_val=min(wet_logs,key=lambda x:hashlib.sha256(('42:'+x).encode()).hexdigest())
    splits={s:[] for s in ('train','val','test','night')}
    for original,rows in originals.items():
        for old in rows:
            row=dict(old);env=labels[row['scene']]['class_id']
            split='night' if env=='night' else 'val' if row['log_token']==wet_val else original
            row.update(original_split=original,split=split,environment=env,environment_index={'day_ordinary':0,'day_rain_wet':1,'night':-1}[env])
            splits[split].append(row)
    (RUN/'data').mkdir(parents=True,exist_ok=True)
    support={}
    for split,rows in splits.items():
        rows.sort(key=lambda x:x['pair_id'])
        write_rows(RUN/f'data/{split}.jsonl',rows)
        support[split]={c:{'pairs':len(v:=[x for x in rows if x['environment']==c]),
                           'exposures':len({x['exposure_key'] for x in v}),
                           'scenes':len({x['scene'] for x in v}),'logs':len({x['log_token'] for x in v})}
                        for c in sorted({x['environment'] for x in rows})}
    groups={s:{x['log_token'] for x in rows} for s,rows in splits.items()}
    for a in groups:
        for b in groups:
            if a!=b and groups[a]&groups[b]:raise RuntimeError('Cross-split log leakage')
    rows=splits['train'];variants=collections.Counter(x['exposure_key'] for x in rows)
    normalizer=len(rows)/len(variants)
    for name,seed in [('common',42),('branch',43)]:
        ledger=[]
        for epoch in range(2):
            order=list(rows);random.Random(seed+epoch).shuffle(order)
            ledger.extend({'pair_id':x['pair_id'],'epoch':epoch,'weight':normalizer/variants[x['exposure_key']],
                           'environment_index':x['environment_index']} for x in order)
        write_rows(RUN/f'data/{name}_ledger.jsonl',ledger)
    base=json.loads((BASE/'harmonizer_rank/configs/static.json').read_text())
    updates=2*((len(rows)+7)//8)
    for method,rank,mode in [('common',8,'static'),('uniform8',8,'static'),('uniform16',16,'static'),('bank',8,'bank')]:
        cfg=dict(base,rank=rank,lora_alpha=rank,routing_mode=mode,
                 trainable_parameters=25600*rank*(2 if mode=='bank' else 1),
                 samples=2*len(rows),total_updates=updates,
                 initial_adapter=None if method=='common' else str(RUN/'training/common/final.pt'),
                 initial_adapter_sha256=None,
                 test_selection_policy='Fixed final checkpoint; no test-based selection',
                 authorization='Active user goal: whole-image scene experts, 2026-12-06',
                 validation_per_scene=8)
        save(CODE/f'configs/{method}.json',cfg)
    protocol={'status':'frozen','date_utc':'2026-12-06','classes':['day_ordinary','day_rain_wet'],
              'night':'descriptive only; unique log excluded from formal train/validation/test',
              'wet_validation_log':wet_val,'wet_validation_choice':'minimum SHA256(42:log) among original training rain/wet logs; independent of image scores',
              'support':support,'labels_sha256':sha(labels_path),
              'data_sha256':{p.name:sha(p) for p in sorted((RUN/'data').glob('*.jsonl'))},
              'config_sha256':{p.stem:sha(p) for p in sorted((CODE/'configs').glob('*.json'))},
              'common_passes':2,'branch_passes':2,'samples_per_stage':2*len(rows),'updates_per_stage':updates,
              'bank_optimizer':'one shared global schedule; known input environment selects one independent expert per image; SUM gradient synchronization; both experts share global AdamW update clock',
              'bank_budget':'same sample order, weights, total presentations and updates as uniform8/uniform16',
              'initialization':'official Harmonizer -> new common rank8 -> function-preserving copies/expansion for three branches; old U excluded',
              'router_candidates':['semantic','degradation','combined'],
              'router_selection':'train-log grouped CV chooses regularization; validation log-balanced balanced accuracy chooses representation; test only after lock',
              'preprocessing':'full-field RGB BICUBIC 224 square, CLIP mean/std; no GT or mask input to router',
              'external':'UniRestorer official full model on fixed development samples; availability/loading must be verified',
              'storage':'native metrics for every member; fixed native visual subset; common 512 PNG outputs for full shared evaluation',
              'evaluation':['full native validation/test all individual experts, uniform baselines, known-label route, predicted route, swapped route','common fixed 512 evaluation using existing scorers','per-environment and per-log differences, fixed-case visual review'],
              'limitations':['single rain/wet held-out test log','historically inspected original test set','official pretraining membership unknown','environment labels previously assistant-reviewed, not independent human ground truth']}
    save(RUN/'protocol.json',protocol)
    print(json.dumps({'status':'frozen','support':support,'updates':updates,'samples':2*len(rows)},ensure_ascii=False))

if __name__=='__main__':main()
