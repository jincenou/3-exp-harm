"""Bind existing official-base MoE adapters to the common unseen-log cohort."""
from .common import ROOT, WORK, RUN, WEIGHTS, EXPECTED, lines, read_json, save_json, sha
from .moe_runtime import REGISTRY
from .merge_data import write_rows

OUT=ROOT/'runs/shared_moe_512x288_20261205'
LONG=ROOT/'runs/shared_long_512x288_20261205'


def main():
    ready=read_json(OUT/'preflight.json');assert ready['status']=='passed'
    assert sha(REGISTRY)==ready['registry_sha256']
    for name,value in ready['source_sha256'].items():assert sha(ROOT/name)==value
    source=read_json(LONG/'protocol.json');assert sha(LONG/'records.jsonl')==source['records_sha256']
    for name,value in source['source_sha256'].items():assert sha(ROOT/name)==value
    rows=lines(LONG/'records.jsonl');assert len(rows)==2780 and sum(r['score'] for r in rows)==2732
    logs={r['log_token'] for r in rows};assert len(logs)==3
    official_scenes={r['name']:r['log_token'] for r in read_json('/mnt/public_data/nuScenes/v1.0-trainval/scene.json')}
    exposure={};identity={}
    for split in ('train','val','test'):
        path=WORK/'dh_moe/audit'/f'{split}.jsonl';rs=lines(path)
        recorded={official_scenes[r['scene']] for r in rs}
        exposure[split]={'path':str(path),'sha256':sha(path),'logs':sorted(recorded),'common_overlap_logs':sorted(logs&recorded)}
        if split in ('train','val'):assert not logs&recorded
    registry=read_json(REGISTRY)
    for method in ('B1','B2','B3'):
        cfg=registry['methods']['moe_'+method]
        for path,value in cfg['source_hashes'].items():assert sha(path)==value
        identity[method]=cfg
    target=OUT/'records.jsonl'
    if target.exists():assert lines(target)==rows
    else:write_rows(target,rows)
    code=['harmonizer_eval/prepare_moe.py','harmonizer_eval/moe_worker.py','harmonizer_eval/moe_runtime.py',
          'harmonizer_eval/runtime.py','harmonizer_eval/sequence_runtime.py','harmonizer_eval/common.py',
          'vendor/existing_moe/experts.py','vendor/existing_moe/adapter_autocast.py','vendor/existing_moe/PROVENANCE.json']
    protocol={'schema':1,'status':'frozen_before_formal_moe_predictions','name':'shared_moe_512x288_v1',
        'source_long_protocol_sha256':sha(LONG/'protocol.json'),'records_sha256':sha(target),
        'source_sha256':{n:sha(ROOT/n) for n in code},'preflight_sha256':sha(OUT/'preflight.json'),
        'registry_sha256':sha(REGISTRY),'methods':identity,'base':{'path':str(WEIGHTS),'sha256':EXPECTED[WEIGHTS]},
        'training_exposure':exposure,'inference':dict(source['inference'],history_length=0,history_branch='A0',
            cold_start='Every frame has no history; exclude first4 only to match the common long comparison cohort',
            history_feedback='none',adapter_precision='FP32 parameters; BF16 autocast scoped to original adapter forward'),
        'inference_records':2780,'scoring_records':2732,'scoring_records_per_condition':683,'scenes':3,'logs':sorted(logs),
        'selection':'Existing final1500 checkpoints fixed by original training protocol; t250 inherited; no new validation selection or training',
        'methods_explained':{'B1':'two rank4 experts, constant half gates','B2':'two rank4 experts, shared sigmoid mean gate','B3':'two rank4 experts, separate sigmoid gates'},
        'official_reference':str(LONG/'methods/official_A0'),'qualification':source['qualification'],
        'comparison_scope':'Four exact common conditions:30k/5k x unedited/multi. Different original training resolutions and objectives remain provenance, not controlled architecture-only factors.',
        'other_adapter_family':'dh_scene G/G_continue/E0/E1/mean/routed/permuted retained in shared registry; a separate image-global expert family, not aliases for B1/B2/B3.'}
    p=OUT/'protocol.json'
    if p.exists():assert read_json(p)==protocol
    else:save_json(p,protocol)
    print('MOE_PROTOCOL_FROZEN',sha(p),flush=True)


if __name__=='__main__':main()
