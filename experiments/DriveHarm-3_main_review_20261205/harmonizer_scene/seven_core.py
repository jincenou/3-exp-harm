"""FID-only adapter for the existing common scorer; no old DINO-struct metric."""
import argparse
from collections import defaultdict
import hashlib
import numpy as np
from PIL import Image
from harmonizer_eval.common import image,sha,lines,read_json,save_json
from harmonizer_eval.metrics import Metrics
from harmonizer_eval.seven_metrics import configure
from harmonizer_eval.statistics import fid
from harmonizer_eval.score_predictions import validate_manifest
from .seven import RUN,SEVEN,OUT,verify_parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);a=p.parse_args();verify_parent();configure()
    manifest=RUN/f'shared/{a.method}/scoring_manifest.jsonl';rows=lines(manifest);validate_manifest(rows)
    directory=SEVEN/f'methods/scene_{a.method}/core';directory.mkdir(parents=True,exist_ok=True)
    card=RUN/f'shared/{a.method}/model_card.json'
    for weight in read_json(card)['checkpoints']:
        if sha(weight['path'])!=weight['sha256']:raise RuntimeError('Model checkpoint changed')
    identity={'manifest_sha256':sha(manifest),'model_card_sha256':sha(card),'parent_metric_protocol_sha256':sha(OUT/'protocol.yaml'),
              'source_sha256':sha(__file__),'feature_order':['gt','input','prediction'],'metric':'FID only; original Inception features and statistics.fid'}
    if (directory/'summary.json').exists():
        if read_json(directory/'protocol.json')!=identity:raise RuntimeError('FID identity changed')
        if read_json(directory/'summary.json')['features_sha256']!=sha(directory/'features.npz'):raise RuntimeError('FID feature cache changed')
        return
    save_json(directory/'protocol.json',identity);model=Metrics(dino=False);features=[];hashes=[]
    for i,row in enumerate(rows):
        gt=image(row['paths']['gt'],row['sha256']['gt']);inp=image(row['paths']['input'],row['sha256']['input'])
        if sha(row['paths']['prediction'])!=row['sha256']['prediction']:raise RuntimeError('Prediction identity mismatch')
        with Image.open(row['paths']['prediction']) as p:
            if p.size!=(512,288) or p.mode!='RGB' or p.format!='PNG':raise RuntimeError('Unexpected output pixels')
            pred=p.copy()
        pics=[gt,inp,pred];features.append(model.features(pics));hashes.append([hashlib.sha256(np.asarray(x).tobytes()).hexdigest() for x in pics])
        if (i+1)%100==0:print('FID_FEATURES',i+1,len(rows),flush=True)
    f=np.stack(features);target=directory/'features.npz'
    np.savez_compressed(target,ids=np.array([r['id'] for r in rows]),features=f,rgb_sha256=np.asarray(hashes))
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups['/'.join((r['cohort'],r['split'],r['quality']))].append(i)
    summary={key:{'n':len(ids),'fid_order':['input','prediction'],'fid':fid(f[ids,0],f[ids,1:].transpose(1,0,2)).tolist()} for key,ids in groups.items()}
    save_json(directory/'summary.json',{'status':'complete','protocol_sha256':sha(directory/'protocol.json'),'features_sha256':sha(target),'model_id':'scene_'+a.method,'groups':summary})

if __name__=='__main__':main()
