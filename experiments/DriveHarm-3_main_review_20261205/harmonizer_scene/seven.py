"""New method registration and paths; frozen seven-metric numerical cores reused."""
import argparse
import copy
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from harmonizer_eval.common import lines,read_json,save_json,sha,image
from .prepare import BASE,RUN,CODE

PARENT=BASE/'runs/seven_metrics_512x288_20261206'
STANDARD=PARENT/'evaluation'
SEVEN=RUN/'seven'
OUT=SEVEN/'evaluation'
PARENT_SHA='e2a0c43f3c7022987edb89792505d3d0150bd538af4dff8609f80ed85169bfb2'
METHODS=('A0','common','uniform8','uniform16','E0','E1','known','predicted','swapped')

def verify_parent():
    if sha(STANDARD/'protocol.yaml')!=PARENT_SHA:raise RuntimeError('Standard seven-metric protocol changed')
    cfg=read_json(STANDARD/'protocol.yaml')
    for path,expected in cfg['files'].items():
        if sha(BASE/path)!=expected:raise RuntimeError('Standard source/data changed: '+path)
    for path,expected in cfg['weights'].items():
        if sha(path)!=expected:raise RuntimeError('Standard metric weights changed: '+path)
    return cfg

def reuse_a0():
    verify_parent();reg=next(r for r in read_json(STANDARD/'methods.json') if r['model_id']=='official_A0')
    source=Path(reg['directory']);out=RUN/'shared/A0';out.mkdir(parents=True,exist_ok=True)
    card=dict(reg['model_card'],model_id='scene_A0',checkpoint_identity='scene_A0',method='A0',
              reused_from={'directory':str(source),'model_card_sha256':reg['model_card_sha256'],'parent_protocol_sha256':PARENT_SHA})
    save_json(out/'model_card.json',card);identity=sha(out/'model_card.json')
    rows=lines(BASE/'runs/shared_moe_512x288_20261205/records.jsonl')
    for row in rows:
        note=read_json(source/'records'/f"{row['id']}.json")
        if note['input_sha256']!=row['sha256']['input'] or sha(note['prediction_path'])!=note['prediction_sha256']:raise RuntimeError('A0 cache identity mismatch')
        with Image.open(note['prediction_path']) as p:
            if p.size!=(512,288) or p.mode!='RGB':raise RuntimeError('Incompatible A0 pixels')
        note.update(model_id='scene_A0',model_card_sha256=identity,reused_parent_record_sha256=sha(source/'records'/f"{row['id']}.json"))
        save_json(out/'records'/f"{row['id']}.json",note)
    save_json(out/'reuse.json',{'status':'passed','records':len(rows),'parent_protocol_sha256':PARENT_SHA})

def register():
    parent=verify_parent();OUT.mkdir(parents=True,exist_ok=True)
    rows=lines(STANDARD/'evaluation_manifest.jsonl');registry=[]
    for row in rows:row['predictions']={}
    for method in METHODS:
        directory=RUN/f'shared/{method}';records=lines(directory/'scoring_manifest.jsonl')
        if [r['id'] for r in records]!=[r['id'] for r in rows]:raise RuntimeError('Standard sample order mismatch')
        for standard,r in zip(rows,records):
            for key in ['scene','log_token','cohort','quality','camera','timestamp_us','sample_data_token']:
                if standard[key]!=r[key]:raise RuntimeError('Standard member metadata differs')
            if any(standard['sha256'][k]!=r['sha256'][k] for k in ['input','gt']):raise RuntimeError('Reference file identity mismatch')
            path=r['paths']['prediction']
            if sha(path)!=r['sha256']['prediction']:raise RuntimeError('Prediction changed')
            with Image.open(path) as p:
                if p.mode!='RGB' or p.size!=(512,288) or p.format!='PNG':raise RuntimeError('Wrong shared output pixels')
                rgb=hashlib.sha256(np.asarray(p).tobytes()).hexdigest()
            standard['predictions']['scene_'+method]={'path':path,'sha256':r['sha256']['prediction'],'rgb_sha256':rgb}
        registry.append({'model_id':'scene_'+method,'method':method,'directory':str(directory),
                         'model_card':read_json(directory/'model_card.json'),'model_card_sha256':sha(directory/'model_card.json'),
                         'core':str(SEVEN/f'methods/scene_{method}/core'),'extensions':str(SEVEN/f'methods/scene_{method}/extensions')})
    (OUT/'evaluation_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    save_json(OUT/'methods.json',registry)
    for name in ['clips.jsonl','assets.jsonl','excluded_assets.jsonl']:shutil.copyfile(STANDARD/name,OUT/name)
    cfg=copy.deepcopy(parent);cfg.update(name='scene_experts_seven_metrics_512x288_v1',status='registered_for_fixed_new_methods',
        parent_protocol={'path':str(STANDARD/'protocol.yaml'),'sha256':PARENT_SHA},
        comparisons={'primary_mechanism_baseline':'scene_uniform8','capacity_control':'scene_uniform16','history_matched_external_baseline':'trained3000_A0',
                     'diagnostic_only':['scene_known','scene_swapped'],'historical_test_inspection':True},
        training={'this_registration_changes_training':False,'training_protocol_sha256':sha(RUN/'protocol.json')})
    for name in ['evaluation_manifest.jsonl','methods.json','clips.jsonl','assets.jsonl','excluded_assets.jsonl']:
        cfg['files'][str((OUT/name).relative_to(BASE))]=sha(OUT/name)
    for name in ['seven.py','seven_core.py','seven_collect.py']:
        cfg['files']['harmonizer_scene/'+name]=sha(CODE/name)
    save_json(OUT/'protocol.yaml',cfg);token=sha(OUT/'protocol.yaml')
    for method in ['Input','GT']:
        source=PARENT/'methods'/method;receipt=read_json(source/'complete.json')
        if receipt['protocol_sha256']!=PARENT_SHA:raise RuntimeError('Reference protocol mismatch')
        dest=SEVEN/'methods'/method;dest.mkdir(parents=True,exist_ok=True)
        for name,digest in receipt['artifacts'].items():
            if sha(source/name)!=digest:raise RuntimeError('Reference cache changed')
            if not (dest/name).exists():(dest/name).symlink_to(source/name)
        with np.load(source/'features.npz') as z:
            if z['ids'].tolist()!=[r['id'] for r in rows] or z['asset_ids'].tolist()!=[r['id'] for r in lines(OUT/'assets.jsonl')]:raise RuntimeError('Reference feature membership mismatch')
        save_json(dest/'complete.json',dict(receipt,protocol_sha256=token,reused_from=str(source),parent_receipt_sha256=sha(source/'complete.json')))
    profile=SEVEN/'extension_profile';profile.mkdir(exist_ok=True)
    for name in ['protocol.json','preflight.json']:shutil.copyfile(BASE/'runs/shared_extensions_512x288_20261205'/name,profile/name)
    print('SEVEN_REGISTERED',token,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['reuse-a0','register','features','asset-fid','extensions']);p.add_argument('--method');a=p.parse_args()
    if a.action=='reuse-a0':reuse_a0();return
    if a.action=='register':register();return
    from harmonizer_eval import seven_worker,seven_asset_distance
    seven_worker.RUN=SEVEN;seven_worker.OUT=OUT
    seven_asset_distance.RUN=SEVEN;seven_asset_distance.OUT=OUT
    if a.action=='features':
        sys.argv=['seven_worker','--method','scene_'+a.method];seven_worker.main()
    elif a.action=='asset-fid':seven_asset_distance.compute('scene_'+a.method)
    else:
        from harmonizer_eval import score_extensions
        score_extensions.PROFILE=SEVEN/'extension_profile'
        dest=SEVEN/f'methods/scene_{a.method}'
        sys.argv=['score_extensions','--manifest',str(RUN/f'shared/{a.method}/scoring_manifest.jsonl'),
                  '--core-scores',str(dest/'core'),'--output',str(dest/'extensions'),'--clips',str(OUT/'clips.jsonl')]
        score_extensions.main()

if __name__=='__main__':main()
