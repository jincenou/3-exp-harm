"""Per-environment specialization matrix from identical full native members."""
import json
import numpy as np
from collections import defaultdict
from .prepare import RUN
from harmonizer_eval.common import lines,read_json,save_json,sha

def aggregate(records,key):
    exposures=defaultdict(list);meta={}
    for r in records:
        if r[key] is None:continue
        exposures[r['exposure_key']].append(r[key]);meta[r['exposure_key']]=r
    scenes=defaultdict(list);logs=defaultdict(list);classes=defaultdict(list)
    for exposure,v in exposures.items():scenes[meta[exposure]['scene']].append(float(np.mean(v)))
    scene_scores={k:float(np.mean(v)) for k,v in scenes.items()};scene_meta={r['scene']:r for r in records}
    for scene,value in scene_scores.items():logs[scene_meta[scene]['log_token']].append(value);classes[scene_meta[scene]['environment']].append(value)
    return {'scene_equal':float(np.mean(list(scene_scores.values()))),'scenes':scene_scores,
            'logs':{k:float(np.mean(v)) for k,v in logs.items()},'environments':{k:float(np.mean(v)) for k,v in classes.items()}}

def main():
    result={};methods=['A0','common','uniform8','uniform16','E0','E1']
    for split in ['val','test']:
        manifest=lines(RUN/f'data/{split}.jsonl');ids=[r['pair_id'] for r in manifest];records={}
        for method in methods:
            out=RUN/f'native/{split}/{method}';identity=sha(out/'protocol.json');rs=[]
            for key in ids:
                r=read_json(out/'records'/f'{key}.json')
                if r['protocol_sha256']!=identity or r['event']['dit_calls']!=1:raise RuntimeError('Invalid native result')
                rs.append(r)
            records[method]=rs
        for method in ['known','predicted','swapped']:
            indexes=[r['input_router']['expert'] if method=='predicted' else r['environment_index'] for r in records['E0']]
            if method=='swapped':indexes=[1-x for x in indexes]
            records[method]=[dict(records['E'+str(index)][i],selected_expert=index) for i,index in enumerate(indexes)]
        summaries={m:{metric:aggregate(rs,metric) for metric in ['lpips','asset_lpips']} for m,rs in records.items()}
        delta={m:{metric:{'scene_equal':summaries[m][metric]['scene_equal']-summaries['uniform8'][metric]['scene_equal'],
                           'environments':{c:summaries[m][metric]['environments'][c]-summaries['uniform8'][metric]['environments'][c] for c in summaries[m][metric]['environments']}}
                    for metric in ['lpips','asset_lpips']} for m in summaries}
        rng=np.random.default_rng(42);uncertainty={}
        for method in ['uniform16','known','predicted','swapped']:
            logs=sorted(summaries[method]['lpips']['logs']);diff=np.array([summaries[method]['lpips']['logs'][k]-summaries['uniform8']['lpips']['logs'][k] for k in logs])
            draw=rng.integers(len(logs),size=(2000,len(logs)));uncertainty[method]={'log_equal_delta':float(diff.mean()),'paired_log_bootstrap_ci':np.percentile(diff[draw].mean(1),[2.5,97.5]).tolist(),
              'note':'Log-equal uncertainty is separately labeled; main value remains scene equal; one wet test log cannot establish wet-domain variability.'}
        result[split]={'scores':summaries,'minus_uniform8':delta,'uncertainty':uncertainty}
        cases=[]
        for i,base in enumerate(records['uniform8']):
            new=records['predicted'][i]
            if base['prediction'] and new['prediction']:
                cases.append({'pair_id':base['pair_id'],'scene':base['scene'],'environment':base['environment'],
                              'lpips_delta':new['lpips']-base['lpips'],'uniform8':base['prediction'],'predicted':new['prediction']})
        save_json(RUN/f'reports/{split}_visual_candidates.json',sorted(cases,key=lambda r:r['lpips_delta']))
    save_json(RUN/'reports/native.json',result)
    print('NATIVE_SCENE_REPORT_COMPLETE',flush=True)

if __name__=='__main__':main()
