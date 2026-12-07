"""Analyze full native members without changing any model, route or checkpoint."""
import argparse
import numpy as np
from harmonizer_scene.prepare import RUN
from harmonizer_scene.native_report import aggregate
from harmonizer_eval.common import lines,read_json,save_json,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['val','test'],required=True);a=p.parse_args()
    rows=lines(RUN/f'data/{a.split}.jsonl');records={}
    for method in ['A0','common','uniform8','uniform16','E0','E1']:
        out=RUN/f'native/{a.split}/{method}'
        if len(list(out.glob('complete_*.json')))!=4:raise RuntimeError('All shards required: '+method)
        identity=sha(out/'protocol.json');v=[read_json(out/'records'/f"{r['pair_id']}.json") for r in rows]
        if any(x['protocol_sha256']!=identity for x in v):raise RuntimeError('Mismatched score identity')
        records[method]=v
    for method in ['known','predicted','swapped']:
        indexes=[r['input_router']['expert'] if method=='predicted' else r['environment_index'] for r in records['E0']]
        if method=='swapped':indexes=[1-i for i in indexes]
        records[method]=[dict(records['E'+str(index)][i],selected_expert=index) for i,index in enumerate(indexes)]
    scores={m:aggregate(v,'lpips') for m,v in records.items()}
    by_environment={}
    for env in sorted({r['environment'] for r in rows}):
        idx=[i for i,r in enumerate(rows) if r['environment']==env];known=rows[idx[0]]['environment_index']
        by_environment[env]={'pairs':len(idx),'logs':len({rows[i]['log_token'] for i in idx}),
            'classification_errors':sum(records['E0'][i]['input_router']['expert']!=known for i in idx),
            'matching_expert_lower_lpips_pair_count':sum(records['E'+str(known)][i]['lpips']<records['E'+str(1-known)][i]['lpips'] for i in idx),
            'lpips_scene_equal':{m:s['environments'][env] for m,s in scores.items()}}
    deltas={m:s['scene_equal']-scores['uniform8']['scene_equal'] for m,s in scores.items()}
    scene_logs={r['scene']:r['log_token'] for r in rows};logs=sorted(set(scene_logs.values()))
    counts=np.array([sum(v==log for v in scene_logs.values()) for log in logs])
    draws=np.random.default_rng(42).integers(len(logs),size=(20000,len(logs)));uncertainty={}
    for method in ['uniform16','known','predicted','swapped']:
        sums=np.array([sum(scores[method]['scenes'][scene]-scores['uniform8']['scenes'][scene]
                           for scene,group in scene_logs.items() if group==log) for log in logs])
        estimate=float(sums.sum()/counts.sum())
        if abs(estimate-deltas[method])>1e-12:raise RuntimeError('Bootstrap point estimator changed')
        sampled=sums[draws].sum(1)/counts[draws].sum(1)
        uncertainty[method]={'scene_equal_delta':estimate,'log_cluster_bootstrap_percentile_95':np.percentile(sampled,[2.5,97.5]).tolist(),
                             'log_count':len(logs),'per_scene_deltas':{scene:scores[method]['scenes'][scene]-scores['uniform8']['scenes'][scene] for scene in scene_logs}}
    interaction=(scores['E1']['environments']['day_rain_wet']-scores['E0']['environments']['day_rain_wet'])-(scores['E1']['environments']['day_ordinary']-scores['E0']['environments']['day_ordinary'])
    result={'split':a.split,'scope':'All native members, fixed final checkpoints, no model/route retuning; LPIPS not comparable numerically to common 512 seven-metric table',
        'scores':scores,'minus_uniform8':deltas,'environment_expert_matrix':by_environment,
        'uncertainty':uncertainty,'bootstrap_note':'Resample independent log clusters, retaining the scene-equal estimator. Single training seed; does not measure training variance. Only one wet held-out log.',
        'predicted_minus_known_lpips':scores['predicted']['scene_equal']-scores['known']['scene_equal'],
        'wet_vs_ordinary_expert_interaction':interaction,'interaction_definition':'(E1-E0) wet minus (E1-E0) ordinary; a negative interaction alone does not prove that the matching expert wins both classes.'}
    save_json(RUN/f'reports/{a.split}_specialization.json',result)
    print({m:round(s['scene_equal'],8) for m,s in scores.items()},flush=True);print(by_environment,flush=True)

if __name__=='__main__':main()
