"""Freeze shared extension metrics and bind all four long-cohort clip conditions."""
from .common import ROOT, Path, read_json, lines, sha, save_json
from .extension_metrics import EXT_WEIGHTS, source_identity, verify_weights
from .merge_data import write_rows

OUT=ROOT/'runs/shared_extensions_512x288_20261205'
LONG=ROOT/'runs/shared_long_512x288_20261205'


def main():
    verify_weights();ready=read_json(OUT/'preflight.json')
    assert ready['status']=='passed' and ready['source_sha256']==source_identity()
    assert ready['preflight_code_sha256']==sha(ROOT/'harmonizer_eval/extension_preflight.py')
    long=read_json(LONG/'protocol.json');assert sha(LONG/'records.jsonl')==long['records_sha256']
    source=Path(long['fvd_clip_source']);assert sha(source)==long['fvd_clip_source_sha256']
    raw=lines(source);assert len(raw)==36
    records=lines(LONG/'records.jsonl');lookup={(r['source_sequence'],r['quality'],r['edit_mode'],r['frame_index']):r for r in records}
    clips=[]
    # Source long cohort is explicitly 30k/5k, not the production release.
    for quality in ('30k','5k'):
        for edit in ('none','multi'):
            used=set()
            for clip in raw:
                rs=[]
                for key,token,ts in zip(clip['frame_ids'],clip['sample_data_tokens'],clip['timestamps_us']):
                    seq,index=key.rsplit('/',1);r=lookup[(seq,quality,edit,int(index))]
                    assert r['sample_data_token']==token and r['timestamp_us']==ts and r['score']
                    assert r['id'] not in used;used.add(r['id']);rs.append(r)
                assert len(rs)==16 and len({r['sequence'] for r in rs})==1
                assert all(b['frame_index']==a['frame_index']+1 and 0<b['timestamp_us']-a['timestamp_us']<=125000 for a,b in zip(rs,rs[1:]))
                clips.append({'id':clip['clip_id']+'__'+quality+'__'+edit,'record_ids':[r['id'] for r in rs],
                    'scene':clip['scene'],'log_token':clip['log_token'],'camera':clip['camera'],
                    'cohort':'long_'+edit,'quality':quality,'split':'test','source_clip_id':clip['clip_id'],
                    'timestamps_us':clip['timestamps_us'],'effective_fps':clip['effective_fps']})
            assert len(used)==576
    path=OUT/'clips.jsonl'
    if path.exists():assert lines(path)==clips
    else:write_rows(path,clips)
    sources=source_identity()
    sources.update({str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'harmonizer_eval'/n for n in ['prepare_extensions.py','score_extensions.py','common.py','score_predictions.py']]})
    protocol={'schema':1,'status':'frozen_before_formal_extension_scores','name':'shared_512x288_lpips_fvd_v1',
        'preflight_sha256':sha(OUT/'preflight.json'),'core_long_protocol_sha256':sha(LONG/'protocol.json'),
        'source_clip_manifest':str(source),'source_clip_manifest_sha256':sha(source),'clips_sha256':sha(path),
        'source_sha256':sources,'weights':{str(p):v for p,v in EXT_WEIGHTS.items()},
        'pixels':'Native input/GT use shared RGB LANCZOS 512x288; prediction already RGB PNG 512x288; exact RGB hashes must equal completed shared core scores.',
        'lpips':{'distribution':'0.1.4','network':'VGG16_ImageNet','calibration':'v0.1','spatial':False,
                 'normalization':'uint8 RGB /127.5-1, then official v0.1 scaling layer','precision':'FP32, TF32 off, eval, frozen','batch_size':1,
                 'references':['input_vs_gt','prediction_vs_gt'],'primary_aggregation':'equal mean of per-scene frame means',
                 'secondary_aggregation':'record-weighted mean; report both, never merge them under one label'},
        'fvd':{'detector':'author StyleGAN-V TorchScript conversion of Kinetics-400 FVD I3D','features':400,
               'input':'B,C,T,H,W float0..255, T16; internal rescale[-1,1],224x224 bilinear align_cornersFalse',
               'detector_kwargs':{'rescale':True,'resize':True,'return_features':True},'output':'pre-softmax temporal-mean logits',
               'precision':'FP32, TF32 off, eval, frozen','script_optimized_execution':False,'batch_size':1,'frames':16,'clips_per_condition':36,
               'total_condition_clips':144,'frames_covered_per_condition':576,'max_gap_us':125000,
               'padding':False,'temporal_interpolation':False,'covariance':'FP64 unbiased N-1; same shared Frechet implementation',
               'aggregation':'set-level per quality/edit condition; never average individual clip FVD'},
        'statistics':{'unit':'scene','repeats':1000,'seed':20261203,'seed_group':0,'pairing':'same scene draws for input/prediction and all methods',
                      'limited_scope':'3 scenes/logs only; descriptive small-cohort benchmark, not broad generalization'},
        'historical_scores':'Old 1024x576 LPIPS/FVD retained separately; no reuse of resized old predictions.'}
    target=OUT/'protocol.json'
    if target.exists():assert read_json(target)==protocol
    else:save_json(target,protocol)
    print('EXTENSION_PROTOCOL_FROZEN',len(clips),sha(target),flush=True)


if __name__=='__main__':main()
