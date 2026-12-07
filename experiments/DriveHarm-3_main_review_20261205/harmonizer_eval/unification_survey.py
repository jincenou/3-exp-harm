"""Read-only cross-experiment provenance and split survey; never changes old runs."""
from collections import Counter
from datetime import datetime,timezone
from .common import *

DEST=ROOT/'runs/unification_audit_20261205'


def main():
    scene_source=Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json')
    scene_map={r['name']:r['log_token'] for r in read_json(scene_source)}
    files={};datasets={};data={}
    def remember(path):
        path=Path(path);files[str(path)]={'sha256':sha(path),'bytes':path.stat().st_size}
    def add(name,path,filter_row=None):
        rows=lines(path)
        if filter_row:rows=[r for r in rows if filter_row(r)]
        remember(path);normalized=[]
        for r in rows:
            scene=r['scene'];log=scene_map[scene]
            declared=r.get('log_token') or r.get('log')
            if declared:assert declared==log,(name,scene)
            token=r.get('sample_data_token') or r.get('exposure_token') or r.get('exposure_key') or r.get('exposure_id')
            normalized.append({'scene':scene,'log':log,'exposure':token,'row':r})
        data[name]=normalized
        datasets[name]={'path':str(path),'sha256':sha(path),'records':len(rows),
            'physical_exposures':len({r['exposure'] for r in normalized}) if all(r['exposure'] is not None for r in normalized) else None,
            'scenes':sorted({r['scene'] for r in normalized}),'logs':sorted({r['log'] for r in normalized}),
            'log_mapping':'official nuScenes scene.json, not missing row fields'}
    remember(scene_source)
    for split in ('train','val','test'):
        add('moe/'+split,WORK/'dh_moe/audit'/f'{split}.jsonl')
        add('scene/'+split,WORK/'dh_scene/data'/f'{split}.jsonl')
        for ex,filename in [('A','A_all.jsonl'),('B','B_visible.jsonl')]:
            add(ex+'/'+split,WORK/'dh_quality_shift/manifests'/filename,lambda r,s=split:r['split']==s)
    add('next50',WORK/'dh_quality_shift/manifests/next50_all.jsonl')
    main_logs=set().union(*(set(datasets['A/'+s]['logs']) for s in ('train','val','test')))
    add('next50/main_log_independent',WORK/'dh_quality_shift/manifests/next50_all.jsonl',lambda r:r['log_token'] not in main_logs)
    add('long/all_conditions',WORK/'dh_unified_eval/data/common_long_test_candidate_v1.jsonl')
    add('long/30k_multi_scored',WORK/'dh_unified_eval/data/common_long_test_candidate_v1.jsonl',
        lambda r:r['reconstruction_step']==30000 and r['edit_mode']=='multi' and r['frame_index']>=4)
    trainroot=Path('/mnt/hlk/runs/harmonizer_storm_splatad_paper_512x288_20261202')
    schedule=trainroot/'data_bulk/train.jsonl';add('trained3000/schedule',schedule)
    exposure=read_json(WORK/'dh_history_rollout/b_experiment/audit/user_baseline_split_audit_20261203.json')
    assert set(datasets['trained3000/schedule']['logs'])==set(exposure['train_log_tokens'])
    assert sha(schedule)==read_json(trainroot/'train/STATUS.json')['config']['schedule']
    scopes={'trained3000':set(datasets['trained3000/schedule']['logs']),
            'moe':set(datasets['moe/train']['logs']), 'scene':set(datasets['scene/train']['logs'])}
    overlaps={}
    for name,entry in datasets.items():
        if name=='trained3000/schedule':continue
        overlaps[name]={}
        for model,logs in scopes.items():
            members=[r for r in data[name] if r['log'] in logs]
            overlaps[name][model]={'records_in_training_logs':len(members),
                'overlap_logs':sorted(set(entry['logs'])&logs),'overlap_scenes':sorted({r['scene'] for r in members})}
    weights={str(p):h for p,h in EXPECTED.items()}
    trained=trainroot/'train/model_3000.pkl';weights[str(trained)]=read_json(trainroot/'train/checkpoint_3000.json')['weight_sha256']
    adapters=read_json(WORK/'dh_unified_eval/configs/existing_adapters_v2.json')
    for method,cfg in adapters['methods'].items():
        for path in cfg['checkpoints']:weights[path]=cfg['source_hashes'][path]
    verified={}
    for p,expected in weights.items():
        actual=sha(p);assert actual==expected,p
        verified[p]={'sha256':actual,'bytes':Path(p).stat().st_size,'verified_now':True}
    protocols=[RUN/'protocol.json',RUN/'audit/selection_lock.json',
        WORK/'dh_unified_eval/configs/core_metrics_v1.json',WORK/'dh_unified_eval/configs/aggregation_v1.json',
        WORK/'dh_unified_eval/configs/existing_adapters_v2.json',WORK/'dh_moe/config.json',
        WORK/'dh_scene/configs/base.json',WORK/'dh_history_rollout/configs/protocol_v1.json',
        WORK/'dh_history_rollout/trained_baseline/configs/inference_v1.json',
        WORK/'dh_history_rollout/b_experiment/audit/user_baseline_split_audit_20261203.json',
        WORK/'dh_tau/audit/protocol.json',WORK/'dh_scene_tau/fid/audit/protocol.json',
        trainroot/'train/STATUS.json',trainroot/'train/checkpoint_3000.json']
    for path in protocols:remember(path)
    result={'checked_utc':datetime.now(timezone.utc).isoformat(),'repository':str(ROOT),
            'status':'read_only_survey','datasets':datasets,'training_overlap_by_log':overlaps,
            'weight_registry':verified,'source_files':files,
            'official_pretraining_scope':'not recovered; overlap checks only cover documented local fine-tuning',
            'legacy_inventory_issue':'Old inventory used absent log_token for dh_moe and dh_tau; [null] is not one acquisition log. Recomputed from official scene mapping.'}
    a={r['exposure']:r['row'] for r in data['A/test']}
    matched=[(a[r['exposure']],r['row']) for r in data['long/30k_multi_scored'] if r['exposure'] in a]
    result['main_vs_long_physical_overlap']={'A_test_exposures':len(a),'long_scored_exposures':len(data['long/30k_multi_scored']),
        'shared_exposures':len(matched),'shared_gt_file_sha256':sum(x['versions']['production']['gt_sha256']==y['file_sha256']['gt'] for x,y in matched),
        'shared_production_vs_30k_target_file_sha256':sum(x['versions']['production']['input_sha256']==y['file_sha256']['target'] for x,y in matched),
        'interpretation':'File identities only. Different pools and named reconstruction versions cannot be interchanged.'}
    save_json(DEST/'server_survey.json',result)
    for name,d in datasets.items():
        print(name,d['records'],len(d['scenes']),len(d['logs']),
              'seen_trained3000',overlaps.get(name,{}).get('trained3000',{}).get('records_in_training_logs'),flush=True)
    print('SURVEY_COMPLETE',DEST/'server_survey.json',flush=True)


if __name__=='__main__':main()
