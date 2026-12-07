"""Validation locking and exact set-level curves; no per-image FID."""
import argparse
from collections import Counter
import time
import numpy as np
import torch
from .common import *
from .statistics import fid,select,parity


def load_arrays(phases=('val','rest')):
    rows=lines(RUN/'manifests/records.jsonl')
    values={};protocol_hash=sha(RUN/'protocol.json')
    for phase in phases:
        for path in sorted((RUN/'features'/phase).glob('*.npz')):
            receipt=path.with_suffix('.json')
            if not receipt.exists():continue
            note=read_json(receipt)
            assert note['protocol_sha256']==protocol_hash and note['sha256']==sha(path),path
            with np.load(path,allow_pickle=False) as f:
                arrays={k:f[k] for k in ('indices','ids','features','dino','dino_common','region','rgb_sha256')}
                for j,index in enumerate(arrays['indices']):
                    index=int(index);assert index not in values
                    assert rows[index]['id']==arrays['ids'][j]
                    values[index]={k:arrays[k][j].copy() for k in ('features','dino','dino_common','region','rgb_sha256')}
    return rows,values


def group_rows(rows,experiment,split='all',tag=None,independent=None):
    selected=[r for r in rows if r['experiment']==experiment and (split=='all' or r['split']==split)]
    if tag:selected=[r for r in selected if tag in r['tags']]
    if independent is not None:selected=[r for r in selected if r['log_independent_of_main34']==independent]
    return selected


def curve(rows,values):
    assert len(rows)>1
    features=np.stack([values[r['index']]['features'] for r in rows])
    scores=fid(features[:,0],features[:,1:].transpose(1,0,2))
    result={'n':len(rows),'exposures':len({r['exposure_token'] for r in rows}),
            'scenes':len({r['scene'] for r in rows}),'logs':len({r['log_token'] for r in rows}),
            'fid_order':['input',*GRID],'fid':scores.tolist(),'lowest_timestep':select(scores[1:]),
            'gap_to_minimum':(scores[1:]-scores[1:].min()).tolist(),
            'first_second_gap':float(np.sort(scores[1:])[1]-scores[1:].min())}
    valid=[r for r in rows if r['asset_pair_valid']]
    result['asset_n']=len(valid)
    for name in ('dino','dino_common'):
        result[name]=np.stack([values[r['index']][name] for r in valid]).mean(0).tolist() if valid else None
    return result


def lock_selection():
    rows,values=load_arrays(('val',))
    selected=[r for r in rows if r['split']=='val']
    assert set(values)=={r['index'] for r in selected},'Validation coverage incomplete'
    path=RUN/'audit/selection_lock.json'
    receipts={p.name:sha(p) for p in sorted((RUN/'features/val').glob('*.json'))}
    if path.exists():
        previous=read_json(path)
        assert previous['protocol_sha256']==sha(RUN/'protocol.json')
        assert previous['validation_receipts_sha256']==digest(receipts)
        print('VALIDATION_SELECTION existing lock preserved',flush=True)
        return previous
    result={'protocol_sha256':sha(RUN/'protocol.json'),'source_split':'val','rule':'minimum full-frame FID; equal quality average; tie nearest250 then lower',
            'timesteps':list(GRID),'experiments':{},'statistical_parity':parity(),
            'validation_receipts_sha256':digest(receipts),'validation_records':len(selected)}
    for ex in ('A','B'):
        curves={q:curve([r for r in selected if r['experiment']==ex and r['quality']==q],values) for q in ('production','5k')}
        p=np.array(curves['production']['fid'][1:]);k=np.array(curves['5k']['fid'][1:])
        result['experiments'][ex]={'a':select(p),'b':select(k),'c':select((p+k)/2),'curves':curves}
        print('VALIDATION_SELECTION',ex,json.dumps(result['experiments'][ex]),flush=True)
    save_json(path,result)
    return result


def point_analysis():
    rows,values=load_arrays();assert len(values)==len(rows)==48700
    selection=read_json(RUN/'audit/selection_lock.json')
    groups={}
    for ex in ('A','B','next50'):
        splits=('all','val','test','train') if ex!='next50' else ('all',)
        for split in splits:groups[f'{ex}/{split}']=group_rows(rows,ex,split)
        for tag in ('night','rain','intersection','parking','construction','congestion'):
            subset=group_rows(rows,ex,tag=tag)
            if subset:groups[f'{ex}/type_{tag}']=subset
    for independent in (True,False):
        groups['next50/'+('independent' if independent else 'overlap')]=group_rows(rows,'next50',independent=independent)
    lookup={(r['key'],r['quality']):r for r in rows if r['experiment']=='A'}
    for split in ('all','val','test'):
        groups['A_on_B/'+split]=[lookup[(r['a_key'],r['quality'])] for r in group_rows(rows,'B',split)]
    results={}
    for group,subset in groups.items():
        results[group]={}
        for quality in sorted({r['quality'] for r in subset}):
            members=[r for r in subset if r['quality']==quality]
            results[group][quality]=curve(members,values)
            save_json(RUN/'reports/point_curves.json',results)
            print('CURVE',group,quality,results[group][quality]['fid'],flush=True)
    effects={}
    order=['input',*GRID]
    for ex in ('A','B'):
        choice=selection['experiments'][ex];a,b,c=(order.index(choice[k]) for k in ('a','b','c'))
        p=np.array(results[ex+'/test']['production']['fid']);k=np.array(results[ex+'/test']['5k']['fid'])
        effects[ex]={'a':choice['a'],'b':choice['b'],'c':choice['c'],
            'E_prod':float(p[b]-p[a]),'E_5k':float(k[a]-k[b]),
            'G_prod':float(p[c]-p[a]),'G_5k':float(k[c]-k[b]),'G_mean':float((p[c]-p[a]+k[c]-k[b])/2),
            'test_fid':{'production':p.tolist(),'5k':k.tolist()}}
    save_json(RUN/'reports/test_effects.json',effects)
    # Same-member t350 region contrasts: full/input rows use the identical valid asset cohort.
    regional={}
    for quality in ('production','5k'):
        subset=[r for r in rows if r['experiment']=='B' and r['quality']==quality and r['asset_pair_valid']]
        full=np.stack([values[r['index']]['features'] for r in subset])
        regions=np.stack([values[r['index']]['region'] for r in subset])
        whole=np.stack([full[:,1],full[:,6],regions[:,0],regions[:,1]])
        crops=np.stack([regions[:,3],regions[:,4]])
        regional[quality]={'n':len(subset),'whole_order':['input','t350','inside','outside'],
            'whole_fid':fid(full[:,0],whole).tolist(),'crop_order':['input','t350'],
            'asset_fid':fid(regions[:,2],crops).tolist()}
    save_json(RUN/'reports/t350_regions.json',regional)


def main():
    p=argparse.ArgumentParser();p.add_argument('--select',action='store_true');args=p.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.select:lock_selection()
    else:point_analysis()


if __name__=='__main__':main()
