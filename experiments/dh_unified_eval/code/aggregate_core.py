"""Aggregate the three resolved metrics; keep four unresolved columns null."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from core_metrics import ROOT, imported, save, sha


def arrays(directory, protocol_sha, metric):
    receipt=json.loads((directory/'receipt.json').read_text())
    identity=receipt['identity']
    if (receipt['status']!='complete' or identity['limit']!=0 or
            identity['protocol_sha256']!=protocol_sha or identity['metric']!=metric):
        raise ValueError('Only complete, formal, common-protocol features may be aggregated')
    if receipt['output_sha256']!=sha(directory/'values.npz') or receipt['sources_file_sha256']!=sha(directory/'sources.json'):
        raise ValueError('Metric cache changed')
    with np.load(directory/'values.npz',allow_pickle=False) as stored:
        values=stored['values'];ids=stored['ids'].tolist()
    if values.dtype!=np.float32 or not np.isfinite(values).all() or len(ids)!=len(set(ids)):
        raise ValueError('Invalid feature values or duplicate IDs')
    return values,ids,receipt,json.loads((directory/'sources.json').read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',nargs='+',required=True)
    args=parser.parse_args()
    protocol_path=ROOT/'configs/core_metrics_v1.json';cfg=json.loads(protocol_path.read_text())
    aggregation_path=ROOT/'configs/aggregation_v1.json';acfg=json.loads(aggregation_path.read_text())
    if acfg['core_protocol_sha256']!=sha(protocol_path) or acfg['code_sha256']!=sha(__file__):
        raise ValueError('Aggregation identity mismatch')
    fid=imported(acfg['fid_implementation'],'existing_fid_analysis',acfg['fid_implementation_sha256'])
    fvd=imported(cfg['fvd']['implementation'],'existing_fvd_analysis',cfg['fvd']['implementation_sha256'])
    fid.implementation_identity()
    gt_fid,frame_ids,_,gt_sources=arrays(ROOT/'results/gt/fid',sha(protocol_path),'fid')
    gt_fvd,clip_ids,_,_=arrays(ROOT/'results/gt/fvd',sha(protocol_path),'fvd')
    if len(frame_ids)!=cfg['expected_frames_per_condition'] or len(clip_ids)!=cfg['fvd']['clips']:
        raise ValueError('Reference count differs')
    reference_stats=fid.statistics(gt_fid)
    reference_sha={r['id']:r['sha256'] for r in gt_sources}
    for label in args.labels:
        root=ROOT/'results'/label
        loaded={metric:arrays(root/metric,sha(protocol_path),metric) for metric in ['fid','fvd','lpips']}
        for metric,(values,ids,receipt,sources) in loaded.items():
            if ids!=(clip_ids if metric=='fvd' else frame_ids):
                raise ValueError('Different sample/clip ordering between methods')
            if any(reference_sha[s['id']]!=s['gt_sha256'] for s in sources):
                raise ValueError('Method and reference use different GT bytes')
        if loaded['fid'][0].shape!=gt_fid.shape or loaded['fvd'][0].shape!=gt_fvd.shape:
            raise ValueError('Feature shape mismatch')
        lpips_path=root/'lpips/per_frame.json'
        if loaded['lpips'][2]['per_frame_sha256']!=sha(lpips_path):
            raise ValueError('Per-frame LPIPS records changed')
        per_frame=json.loads(lpips_path.read_text())
        if [x['id'] for x in per_frame]!=frame_ids or not np.array_equal(
                np.asarray([x['lpips'] for x in per_frame],np.float32),loaded['lpips'][0]):
            raise ValueError('LPIPS values do not match paired records')
        by_scene=defaultdict(list)
        for row in per_frame:
            by_scene[row['scene']].append(row['lpips'])
        scene_means={name:float(np.mean(x,dtype=np.float64)) for name,x in by_scene.items()}
        result_fid=fid.standard_fid(fid.statistics(loaded['fid'][0]),reference_stats)
        result_fvd=fvd.frechet(loaded['fvd'][0],gt_fvd)
        result=dict(status='partial_three_of_seven_metrics',method=label,
            metrics={'FID':result_fid['fid'],'FVD':result_fvd,'FID-A*':None,
                     'LPIPS':float(np.mean(list(scene_means.values()))),'DINO':None,'Temporal':None,'Geometry':None},
            missing={name:'definition_not_yet_fixed_no_substitution' for name in cfg['unresolved_metrics']},
            lpips_by_scene=scene_means,frame_count=len(frame_ids),clip_count=len(clip_ids),
            independent_logs=3,fid_details=result_fid,protocol_sha256=sha(protocol_path),
            aggregation_protocol_sha256=sha(aggregation_path),code_sha256=sha(__file__),
            feature_receipts={metric:sha(root/metric/'receipt.json') for metric in loaded},
            reference_receipts={metric:sha(ROOT/'results/gt'/metric/'receipt.json') for metric in ['fid','fvd']})
        save(root/'core_summary.json',result)
        print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
