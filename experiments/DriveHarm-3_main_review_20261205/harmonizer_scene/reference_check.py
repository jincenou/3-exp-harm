"""Full four-condition A0 reproduction before scoring any new method."""
import numpy as np
from harmonizer_eval.common import read_json,lines,save_json,sha
from harmonizer_eval.seven_collect import scene_mean,METRICS
from .seven import STANDARD,SEVEN,OUT,PARENT_SHA,verify_parent

def main():
    verify_parent();rows=lines(OUT/'evaluation_manifest.jsonl');assets=lines(OUT/'assets.jsonl');clips=lines(OUT/'clips.jsonl')
    parent=read_json(STANDARD/'metrics_summary.json');directory=SEVEN/'methods/scene_A0'
    c=np.load(directory/'features.npz');inp=np.load(SEVEN/'methods/Input/features.npz')
    if c['ids'].tolist()!=[r['id'] for r in rows]:raise RuntimeError('Reference sample IDs differ')
    d=c['dino_features'].astype(np.float64);d/=np.linalg.norm(d,axis=1,keepdims=True)
    q=inp['dino_features'].astype(np.float64);q/=np.linalg.norm(q,axis=1,keepdims=True);cos=np.clip((d*q).sum(1),-1,1)
    lp=np.load(directory/'extensions/lpips.npz')['distances'][:,1].astype(np.float64)
    core=read_json(directory/'core/summary.json');ext=read_json(directory/'extensions/summary.json');asset=read_json(directory/'asset_fid.json')
    tolerances={'FID':.001,'FVD':.001,'FID-A*':.001,'LPIPS':1e-6,'DINO':1e-6,'Temporal':1e-12,'Geometry':1e-6}
    errors={};values={}
    for key in parent['groups']:
        cohort,split,quality=key.split('/');idx=[i for i,r in enumerate(rows) if (r['cohort'],r['split'],r['quality'])==(cohort,split,quality)]
        ci=[i for i,r in enumerate(clips) if (r['cohort'],r['split'],r['quality'])==(cohort,split,quality)]
        gi=[i for i,r in enumerate(assets) if r['quality']==quality and r['geometry_valid']] if cohort=='long_multi' else []
        value={'FID':core['groups'][key]['fid'][1],'FVD':ext['groups'][key]['fvd']['values'][1],
               'FID-A*':asset['values'][quality]['FID-A*'] if gi else None,'LPIPS':scene_mean(lp,idx,rows),
               'DINO':scene_mean(cos,idx,rows),'Temporal':float(np.mean(c['temporal'][ci],dtype=np.float64)),
               'Geometry':float(100*(1-np.mean(c['geometry_iou'][gi],dtype=np.float64))) if gi else None}
        expected=parent['groups'][key]['official_A0'];errors[key]={m:None if value[m] is None else value[m]-expected[m] for m in METRICS};values[key]=value
        if any(v is not None and abs(v)>tolerances[m] for m,v in errors[key].items()):raise RuntimeError('A0 numerical reproduction failed: '+str(errors[key]))
    save_json(OUT/'reference_check.json',{'status':'passed','parent_protocol_sha256':PARENT_SHA,'new_protocol_sha256':sha(OUT/'protocol.yaml'),
              'values':values,'full_precision_errors':errors,'predeclared_absolute_tolerances':tolerances})
    print('FULL_A0_SEVEN_METRICS_RECHECK_PASSED',errors,flush=True)

if __name__=='__main__':main()
