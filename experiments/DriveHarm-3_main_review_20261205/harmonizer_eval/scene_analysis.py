"""Descriptive scene curves; validation choices remain fixed."""
import numpy as np
import torch
from .common import *
from .analyze import load_arrays,curve
from .statistics import minimum_shares


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    rows,values=load_arrays();assert len(values)==len(rows)
    path=RUN/'reports/scene_curves.json';result=read_json(path) if path.exists() else {}
    for experiment in ('A','B','next50'):
        chosen=[r for r in rows if r['experiment']==experiment]
        for scene in sorted({r['scene'] for r in chosen}):
            key=experiment+'/'+scene
            if key in result:continue
            result[key]={}
            for quality in sorted({r['quality'] for r in chosen}):
                selected=[r for r in chosen if r['scene']==scene and r['quality']==quality]
                if len(selected)>1:
                    result[key][quality]=curve(selected,values)
                    result[key][quality]['split']=selected[0]['split']
                    result[key][quality]['log_token']=selected[0]['log_token']
            save_json(path,result)
            print('SCENE',key,flush=True)
    # Per-record DINO preferences are descriptive only; no test-time policy is selected.
    dino={}
    for split in ('all','val','test','train'):
        selected=[r for r in rows if r['experiment']=='B' and r['asset_pair_valid'] and (split=='all' or r['split']==split)]
        qualities={q:sorted([r for r in selected if r['quality']==q],key=lambda r:r['key']) for q in ('production','5k')}
        assert [r['key'] for r in qualities['production']]==[r['key'] for r in qualities['5k']]
        dino[split]={'n_pairs':len(qualities['production'])}
        for metric in ('dino','dino_common'):
            arrays={q:np.stack([values[r['index']][metric][1:,0] for r in members]) for q,members in qualities.items()}
            wins={q:np.abs(v-v.min(1,keepdims=True))<=1e-10 for q,v in arrays.items()}
            dino[split][metric]={'reference':'camera_gt','minimum_share':{q:minimum_shares(v).tolist() for q,v in arrays.items()},
                'disjoint_best_timestep_fraction':float((~(wins['production']&wins['5k']).any(1)).mean()),
                'interpretation':'descriptive per-record structural distance, not a deployed timestep selector'}
    save_json(RUN/'reports/per_record_dino_preferences.json',dino)


if __name__=='__main__':main()
