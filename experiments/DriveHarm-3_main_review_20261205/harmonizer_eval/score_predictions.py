"""Shared PNG scoring entry for a fixed model, timestep policy, or sequence method.

The manifest binds each prediction to its native input/GT and frozen 512x288 ROI.
No prediction resizing, model inference, timestep selection, or frame selection occurs.
"""
import argparse
import hashlib
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from .common import ROOT, RUN, WH, EXPECTED, FID_WEIGHTS, DINO_WEIGHTS, Path, sha, lines, read_json, save_json, image
from .metrics import Metrics
from .statistics import fid, SceneMoments, scene_weights, reference_sqrt, from_moments, interval


def rgb_sha(picture):
    return hashlib.sha256(np.asarray(picture).tobytes()).hexdigest()


def validate_manifest(rows):
    assert rows and len({r['id'] for r in rows}) == len(rows), 'Duplicate or empty scoring manifest'
    roles = defaultdict(set)
    for r in rows:
        for key in ('id', 'scene', 'log_token', 'split', 'cohort', 'quality', 'paths', 'sha256', 'asset_valid', 'box', 'common_box'):
            assert key in r, (r.get('id'), key)
        assert r['split'] in ('train', 'val', 'test', 'external', 'engineering')
        roles[r['log_token']].add(r['split'])
        assert set(r['paths']) == set(r['sha256']) == {'gt', 'input', 'prediction'}
        for box in (r['box'], r['common_box']):
            if box is not None:
                assert len(box) == 4 and all(isinstance(v, int) for v in box)
                x0,y0,x1,y1 = box
                assert 0 <= x0 < x1 <= WH[0] and 0 <= y0 < y1 <= WH[1]
        assert not r['asset_valid'] or (r['box'] is not None and r['common_box'] is not None)
    assert all(len(v) == 1 for v in roles.values()), 'The same log has multiple split roles in this profile'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model-card', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scene-bootstrap', action='store_true')
    args = parser.parse_args()
    rows = lines(args.manifest); validate_manifest(rows)
    card = read_json(args.model_card)
    assert card['model_id'] and card['inference']['size_wh'] == list(WH)
    assert card['inference']['prediction_format'] == 'RGB_uint8_PNG'
    assert card['inference']['input_preprocessing'] == 'Pillow_RGB_LANCZOS_512x288'
    assert card['inference']['output_quantization'] == 'clamp_0_1_times255_truncate_uint8'
    for value in card['checkpoints']:
        assert sha(value['path']) == value['sha256'], value['path']
    for path in (FID_WEIGHTS, DINO_WEIGHTS):
        assert sha(path) == EXPECTED[path], path
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (out / 'score.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    contract = {'schema':1, 'manifest_sha256':sha(args.manifest), 'model_card_sha256':sha(args.model_card),
        'model_card':card, 'records':len(rows), 'size_wh':list(WH),
        'feature_order':['gt','input','prediction'], 'dino_order':['input','prediction'],
        'dino_references':['camera_gt','composite_input'], 'aggregation':'record-weighted; repeated GT retained; covariance ddof=1',
        'scene_bootstrap_repeats':1000 if args.scene_bootstrap else 0,
        'source_sha256':{n:sha(ROOT/'harmonizer_eval'/n) for n in ('score_predictions.py','common.py','metrics.py','fid_inception.py','statistics.py')},
        'metric_weights':{str(p):EXPECTED[p] for p in (FID_WEIGHTS,DINO_WEIGHTS)}}
    contract_path = out / 'protocol.json'
    if contract_path.exists():
        assert read_json(contract_path) == contract, 'Refuse to reuse scores under a different contract'
    else:
        save_json(contract_path, contract)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    model = Metrics(dino=any(r['asset_valid'] for r in rows))
    features, distances, common, hashes = [], [], [], []
    for i,r in enumerate(rows):
        gt=image(r['paths']['gt'],r['sha256']['gt'])
        source=image(r['paths']['input'],r['sha256']['input'])
        assert sha(r['paths']['prediction']) == r['sha256']['prediction']
        with Image.open(r['paths']['prediction']) as raw:
            assert raw.format=='PNG' and raw.mode=='RGB' and raw.size==WH, 'Predictions must already be RGB 512x288 PNG'
            predicted=raw.copy()
        pictures=[gt,source,predicted]
        features.append(model.features(pictures)); hashes.append([rgb_sha(p) for p in pictures])
        if r['asset_valid']:
            distances.append(model.distances(pictures,r['box']))
            common.append(distances[-1] if r['box']==r['common_box'] else model.distances(pictures,r['common_box']))
        else:
            distances.append(np.full((2,2),np.nan,np.float32));common.append(np.full((2,2),np.nan,np.float32))
        if (i+1)%100==0 or i==len(rows)-1:print('SHARED_SCORE',i+1,len(rows),flush=True)
    del model
    features=np.stack(features);distances=np.stack(distances);common=np.stack(common)
    target=out/'features.npz';temporary=target.with_suffix('.part')
    with temporary.open('wb') as f:
        np.savez_compressed(f,ids=np.asarray([r['id'] for r in rows]),features=features,
                            dino=distances,dino_common=common,rgb_sha256=np.asarray(hashes))
    temporary.replace(target)
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups['/'.join((r['cohort'],r['split'],r['quality']))].append(i)
    summary={}
    for name,selected in groups.items():
        rs=[rows[i] for i in selected];f=features[selected];d=distances[selected];c=common[selected]
        valid=np.isfinite(d[:,0,0]);scenes=sorted({r['scene'] for r in rs})
        codes=np.asarray([scenes.index(r['scene']) for r in rs])
        result={'n':len(rs),'scenes':len(scenes),'logs':len({r['log_token'] for r in rs}),
                'asset_n':int(valid.sum()),'fid_order':['input','prediction'],
                'fid':fid(f[:,0],f[:,1:].transpose(1,0,2)).tolist() if len(rs)>1 else None,
                'dino':d[valid].mean(0).tolist() if valid.any() else None,
                'dino_common':c[valid].mean(0).tolist() if valid.any() else None}
        if args.scene_bootstrap and len(rs)>1:
            draws=scene_weights(len(scenes),0)
            unique,inverse=np.unique(draws,axis=0,return_inverse=True)
            moments=[SceneMoments(f[:,k],codes) for k in range(3)]
            boot_fid=[];boot_dino=[];boot_common=[]
            for counts in unique:
                weights=counts[codes];xm,xc=moments[0].moments(counts)
                root=reference_sqrt(xc,min(2048,int((weights>0).sum())-1))
                boot_fid.append([from_moments(xm,xc,root,*m.moments(counts)) for m in moments[1:]])
                vw=weights[valid]
                boot_dino.append((d[valid]*vw[:,None,None]).sum(0)/vw.sum() if vw.sum() else np.full((2,2),np.nan))
                boot_common.append((c[valid]*vw[:,None,None]).sum(0)/vw.sum() if vw.sum() else np.full((2,2),np.nan))
            b=np.asarray(boot_fid)[inverse];bd=np.asarray(boot_dino)[inverse];bc=np.asarray(boot_common)[inverse]
            result['bootstrap']={'repeats':1000,'fid_ci':interval(b),'prediction_minus_input_fid_ci':interval(b[:,1]-b[:,0]),
                'dino_ci':interval(bd[np.isfinite(bd[:,0,0])]) if np.isfinite(bd[:,0,0]).any() else None,
                'common_roi_dino_ci':interval(bc[np.isfinite(bc[:,0,0])]) if np.isfinite(bc[:,0,0]).any() else None}
            token=hashlib.sha256(name.encode()).hexdigest()[:16]
            with (out/('bootstrap_'+token+'.npz')).open('wb') as stream:
                np.savez_compressed(stream,scenes=np.asarray(scenes),scene_draw_counts=draws,fids=b,dino=bd,dino_common=bc)
            result['bootstrap']['file']='bootstrap_'+token+'.npz'
        summary[name]=result
    save_json(out/'summary.json',{'status':'complete','protocol_sha256':sha(contract_path),
        'features_sha256':sha(target),'model_id':card['model_id'],'groups':summary})
    print('SHARED_SCORING_COMPLETE',out,flush=True)


if __name__=='__main__':main()
