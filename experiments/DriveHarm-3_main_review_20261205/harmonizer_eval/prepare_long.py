"""Freeze the existing multi-object sequence cohort under the shared pixel protocol."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from .common import *
from .prepare import native_mask, project
from .merge_data import write_rows
from .sequence_runtime import TRAINED, TRAINED_SHA

OUT=ROOT/'runs/shared_long_512x288_20261205'
SOURCES=[ROOT/'harmonizer_eval'/n for n in ('sequence_runtime.py','long_worker.py','prepare_long.py','runtime.py','common.py')]


def main():
    preflight=read_json(OUT/'preflight.json');assert preflight['status']=='passed'
    assert preflight['sequence_runtime_sha256']==sha(ROOT/'harmonizer_eval/sequence_runtime.py')
    manifest=WORK/'dh_unified_eval/data/common_long_test_candidate_v1.jsonl'
    assert sha(manifest)=='f9effa28639f631fef8c7d8924c57e45d5abc67bfdd5cd50c3c48eda326052ad'
    original=lines(manifest);assert len(original)==2780
    survey=read_json(ROOT/'runs/unification_audit_20261205/server_survey.json')
    seen={k:set(survey['datasets'][k]['logs']) for k in ('moe/train','scene/train','trained3000/schedule','moe/val','scene/val')}
    test_logs={r['log_token'] for r in original}
    assert len(test_logs)==3 and all(not(test_logs & v) for v in seen.values())
    assert {r['scene'] for r in original}=={'scene-0018','scene-0103','scene-0637'}
    assert all(r['research_split']=='test' and r['candidate_count']>=2 for r in original)
    masks={r['paths']['masks']['alpha']:r['file_sha256']['masks']['alpha'] for r in original if r['edit_mode']=='multi'}
    with ThreadPoolExecutor(max_workers=8) as pool:
        mask_info=dict(pool.map(native_mask,masks.items()))
    pairs=defaultdict(list)
    for r in original:pairs[(r['sequence_id'],r['frame_index'],r['edit_mode'])].append(r)
    boxes={}
    for key,rs in pairs.items():
        assert {r['reconstruction_step'] for r in rs}=={5000,30000} and len(rs)==2
        assert len({r['sample_data_token'] for r in rs})==len({r['file_sha256']['gt'] for r in rs})==1
        own={};common=None;valid=False
        if rs[0]['edit_mode']=='multi':
            info=[mask_info[r['paths']['masks']['alpha']] for r in rs]
            valid=all(x['box'] is not None for x in info)
            for r,b in zip(rs,info):own[r['reconstruction_step']]=project(b['box'],b['size'])
            if valid:
                assert len({tuple(x['size']) for x in info})==1
                bs=[x['box'] for x in info]
                common=project([min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)],info[0]['size'])
        boxes[key]=(own,common,valid)
    rows=[];sequences=defaultdict(list)
    for raw in original:
        own,common,valid=boxes[(raw['sequence_id'],raw['frame_index'],raw['edit_mode'])]
        quality='5k' if raw['reconstruction_step']==5000 else '30k'
        sequence=f"{raw['sequence_id']}__{quality}__{raw['edit_mode']}"
        r={'id':sequence+f"__{raw['frame_index']:06d}",'sequence':sequence,'source_sequence':raw['sequence_id'],
            'frame_index':raw['frame_index'],'sample_data_token':raw['sample_data_token'],'scene':raw['scene'],
            'log_token':raw['log_token'],'camera':raw['camera'],'timestamp_us':raw['timestamp_us'],
            'split':'test','cohort':'long_'+raw['edit_mode'],'edit_mode':raw['edit_mode'],'quality':quality,
            'paths':{k:raw['paths'][k] for k in ('input','gt')},'sha256':{k:raw['file_sha256'][k] for k in ('input','gt')},
            'asset_valid':valid,'box':own.get(raw['reconstruction_step']),'common_box':common,
            'configured_candidate_count':raw['candidate_count'],'source_gap_before':raw['gap_before'],
            'score':raw['frame_index']>=4,'model_training_log_seen':{k:raw['log_token'] in v for k,v in seen.items()}}
        rows.append(r);sequences[sequence].append(r)
    for seq,rs in sequences.items():
        rs.sort(key=lambda r:r['frame_index'])
        assert [r['frame_index'] for r in rs]==list(range(len(rs)))
        assert all(0<b['timestamp_us']-a['timestamp_us']<=200000 for a,b in zip(rs,rs[1:]))
        assert all(r['source_gap_before'] in ('adjacent_sample_data_next','contiguous','none',None,False) for r in rs[1:])
    rows.sort(key=lambda r:(r['sequence'],r['frame_index']))
    target=OUT/'records.jsonl'
    if target.exists():assert lines(target)==rows
    else:write_rows(target,rows)
    assert sum(r['score'] for r in rows)==2732
    assert sha(TRAINED)==TRAINED_SHA
    protocol={'schema':1,'profile':'shared_long_512x288_v1','status':'frozen_before_predictions',
        'source_manifest':str(manifest),'source_manifest_sha256':sha(manifest),'records_sha256':sha(target),
        'preflight_sha256':sha(OUT/'preflight.json'),'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in SOURCES},
        'checkpoints':{'official':{'path':str(WEIGHTS),'sha256':EXPECTED[WEIGHTS]},'trained3000':{'path':str(TRAINED),'sha256':TRAINED_SHA}},
        'branches':{'A0':'no history','A1':'four past real GTs; oracle reference only','A2':'four past original inputs','A3':'four past own quantized predictions'},
        'inference':{'size_wh':[512,288],'timestep':250,'timestep_selection':'Pre-existing trained3000 and long baseline setting; no tuning on this test cohort',
            'input_preprocessing':'Pillow_RGB_LANCZOS_512x288','output_quantization':'clamp_0_1_times255_truncate_uint8',
            'prediction_format':'RGB_uint8_PNG','history_order':'current slot0 then newest to oldest','history_length':4,
            'cold_start':'first four frames of every source sequence use no history','history_max_gap_us':200000,
            'reset':'new scene/camera/source sequence; larger or undeclared gaps are rejected',
            'history_feedback':'A3 uses saved 512x288 uint8 PNG pixels without native-resolution upsampling',
            'seed':42,'dtype':'BF16','dit_calls_per_prediction':1,'frozen':True},
        'inference_frames_per_method':2780,'scored_frames_per_method':2732,'frames_per_condition':695,'scored_frames_per_condition':683,
        'sequences':len(sequences),'physical_exposures':695,'scenes':3,'logs':sorted(test_logs),
        'training_overlap':{k:sorted(test_logs&v) for k,v in seen.items()},
        'qualification':'No overlap with audited local training/development logs; historical test viewing retained; official pretraining exposure unknown',
        'fvd_clip_source':str(WORK/'dh_unified_eval/data/common_clips16_v1.jsonl'),
        'fvd_clip_source_sha256':sha(WORK/'dh_unified_eval/data/common_clips16_v1.jsonl'),
        'fvd_clip_policy':'Same fixed 36 nonoverlapping 16-frame clips; max gap125000us; 576 frames; no padding/interpolation',
        'differences_from_old_1024_profile':['512x288 LANCZOS input','512x288 output and history feedback without BICUBIC upsample','shared seed42; VAE encode RNG consumption tested false']}
    path=OUT/'protocol.json'
    if path.exists():assert read_json(path)==protocol
    else:save_json(path,protocol)
    print('LONG_PROTOCOL_FROZEN',len(rows),sum(r['score'] for r in rows),len(sequences),flush=True)


if __name__=='__main__':main()
