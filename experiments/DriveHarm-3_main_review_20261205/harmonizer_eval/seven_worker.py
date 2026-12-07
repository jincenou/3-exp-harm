"""Independent feature jobs sharing one frozen manifest and fixed references."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import time
import numpy as np
from PIL import Image
from .common import ROOT, WH, sha, lines, read_json, save_json, image
from .metrics import Metrics
from .seven_metrics import RUN, OUT, Dino, Detector, configure, match, temporal


def pixels(row,method):
    if method in ('Input','GT'):
        role='input' if method=='Input' else 'gt'
        picture=image(row['paths'][role],row['sha256'][role]); expected=row['rgb_sha256'][role]
    else:
        pred=row['predictions'][method]
        assert sha(pred['path'])==pred['sha256'],(row['id'],method)
        with Image.open(pred['path']) as p:
            assert p.size==WH and p.mode=='RGB' and p.format=='PNG'
            picture=p.copy()
        expected=pred['rgb_sha256']
    assert hashlib.sha256(np.asarray(picture).tobytes()).hexdigest()==expected,(row['id'],method,'RGB identity')
    return picture


def verify_protocol():
    config=read_json(OUT/'protocol.yaml') # JSON is a strict YAML subset; no YAML dependency.
    for path,expected in config['files'].items(): assert sha(ROOT/path)==expected,path
    for path,expected in config['weights'].items(): assert sha(path)==expected,path
    return sha(OUT/'protocol.yaml')


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);a=p.parse_args()
    token=verify_protocol(); configure()
    rows=lines(OUT/'evaluation_manifest.jsonl'); assets=lines(OUT/'assets.jsonl'); clips=lines(OUT/'clips.jsonl')
    assert a.method in ('Input','GT') or a.method in rows[0]['predictions']
    directory=RUN/'methods'/a.method;directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=directory/'complete.json'
    if receipt.exists():
        old=read_json(receipt);assert old['protocol_sha256']==token
        for name,expected in old['artifacts'].items(): assert sha(directory/name)==expected
        print('EXISTING_COMPLETE',a.method,flush=True);return
    start=time.monotonic(); fid=Metrics(dino=False); detector=Detector(); dino=None if a.method=='GT' else Dino()
    by_row=defaultdict(list)
    for j,asset in enumerate(assets): by_row[asset['row_index']].append(j)
    membership={key:(j,k) for j,c in enumerate(clips) for k,key in enumerate(c['record_ids'])}
    assert len(membership)==len(clips)*16
    buffered={}; clip_scores=np.full(len(clips),np.nan,np.float64)
    dino_features=np.full((len(rows),768),np.nan,np.float32)
    asset_features=np.full((len(assets),2048),np.nan,np.float32)
    geometry_iou=np.full(len(assets),np.nan,np.float64); detection_log=[]
    with ThreadPoolExecutor(max_workers=4) as reader:
        for start_index in range(0,len(rows),8):
            indices=list(range(start_index,min(len(rows),start_index+8)))
            pictures=list(reader.map(lambda i:pixels(rows[i],a.method),indices))
            if dino is not None: dino_features[indices]=dino(pictures)
            crops=[]; crop_indices=[]; detect_indices=[]; detect_pictures=[]
            for idx,picture in zip(indices,pictures):
                for j in by_row[idx]: crops.append(picture.crop(assets[j]['crop'])); crop_indices.append(j)
                if any(assets[j]['geometry_valid'] for j in by_row[idx]): detect_indices.append(idx);detect_pictures.append(picture)
                if dino is not None and rows[idx]['id'] in membership:
                    cj,position=membership[rows[idx]['id']]
                    if cj not in buffered: buffered[cj]={}
                    buffered[cj][position]=np.array(picture)
                    if len(buffered[cj])==16:
                        clip_scores[cj]=temporal([buffered[cj][k] for k in range(16)]);del buffered[cj]
            for offset in range(0,len(crops),16):
                asset_features[crop_indices[offset:offset+16]]=fid.features(crops[offset:offset+16])
            # Fixed batch=1 avoids detector padding changes with batch membership.
            for idx,picture in zip(detect_indices,detect_pictures):
                detected=detector([picture])[0]; js=[j for j in by_row[idx] if assets[j]['geometry_valid']]
                values,matches=match([assets[j] for j in js],detected);geometry_iou[js]=values
                detection_log.append({'record_id':rows[idx]['id'],'detections':detected,'reference_ids':[assets[j]['id'] for j in js],
                    'matched_detection_indices':matches.tolist(),'ious':values.tolist()})
            if (start_index//8)%12==0 or indices[-1]==len(rows)-1:
                progress={'method':a.method,'completed_frames':indices[-1]+1,'total_frames':len(rows),
                    'elapsed_seconds':time.monotonic()-start,'protocol_sha256':token}
                save_json(directory/'progress.json',progress);print('PROGRESS',progress,flush=True)
    assert np.isfinite(asset_features).all()
    eligible=np.asarray([r['geometry_valid'] for r in assets]);assert np.isfinite(geometry_iou[eligible]).all()
    assert np.isnan(geometry_iou[~eligible]).all()
    if dino is not None:
        assert np.isfinite(dino_features).all() and np.isfinite(clip_scores).all() and not buffered
        np.testing.assert_allclose(np.linalg.norm(dino_features,axis=1),1,atol=2e-6)
    path=directory/'features.npz'
    with path.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,ids=np.array([r['id'] for r in rows]),asset_ids=np.array([r['id'] for r in assets]),
            clip_ids=np.array([c['id'] for c in clips]),dino_features=dino_features,asset_features=asset_features,
            geometry_iou=geometry_iou,temporal=clip_scores)
    path.with_suffix('.part').replace(path)
    log=directory/'detections.jsonl'
    import json
    log.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in detection_log))
    save_json(receipt,{'status':'complete','method':a.method,'protocol_sha256':token,'verified_rgb_frames':len(rows),
        'assets':len(assets),'geometry_references':int(eligible.sum()),'elapsed_seconds':time.monotonic()-start,
        'artifacts':{p.name:sha(p) for p in (path,log)}})
    print('SEVEN_FEATURES_COMPLETE',a.method,flush=True)


if __name__=='__main__':main()
