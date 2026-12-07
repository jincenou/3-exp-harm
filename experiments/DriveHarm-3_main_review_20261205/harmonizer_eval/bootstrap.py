"""Scene-paired exact FID bootstrap with cached duplicate scene draws."""
import argparse
import time
import numpy as np
import torch
from .common import *
from .analyze import load_arrays,group_rows
from .statistics import SceneMoments,reference_sqrt,from_moments,scene_weights,minimum_shares,interval

GROUPS=[('A','all',0),('B','all',1),('next50','all',2),('A','val',3),('B','val',4),
        ('A','test',5),('B','test',6),('next50','independent',7),('next50','overlap',8)]


def run_group(index,a_on_b=False):
    import fcntl
    experiment,split,seed_index=GROUPS[index]
    if a_on_b:assert experiment=='B'
    name=f'{"A_on_B" if a_on_b else experiment}_{split}';path=RUN/'bootstrap'/f'{name}.npz'
    lock=(RUN/'bootstrap'/f'{name}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
    receipt=path.with_suffix('.json');protocol_hash=sha(RUN/'protocol.json')
    if receipt.exists():
        note=read_json(receipt);assert note['protocol_sha256']==protocol_hash and note['sha256']==sha(path)
        print('BOOTSTRAP_COMPLETE existing',name,flush=True);return
    rows,values=load_arrays()
    subset=group_rows(rows,experiment,split if split not in ('independent','overlap') else 'all',
                      independent=(split=='independent') if split in ('independent','overlap') else None)
    if a_on_b:
        lookup={(r['key'],r['quality']):r for r in rows if r['experiment']=='A'}
        # Retain B's repeated variants and ordering while referencing A's feature index.
        subset=[dict(lookup[(r['a_key'],r['quality'])],key=r['key']) for r in subset]
    qualities=sorted({r['quality'] for r in subset});members={q:sorted([r for r in subset if r['quality']==q],key=lambda r:r['key']) for q in qualities}
    scenes=sorted({r['scene'] for r in subset})
    base=members[qualities[0]]
    for q in qualities:assert [r['key'] for r in members[q]]==[r['key'] for r in base]
    codes=np.asarray([scenes.index(r['scene']) for r in base]);draws=scene_weights(len(scenes),seed_index)
    unique,inverse=np.unique(draws,axis=0,return_inverse=True)
    gt=np.stack([values[r['index']]['features'][0] for r in base])
    x=SceneMoments(gt,codes)
    candidates={};dino={};dino_common={}
    gt_hash_by_scene=[{values[r['index']]['rgb_sha256'][0] for r in base if r['scene']==scene} for scene in scenes]
    for q in qualities:
        array=np.stack([values[r['index']]['features'] for r in members[q]])
        np.testing.assert_allclose(array[:,0],gt,atol=2e-5,rtol=2e-5)
        candidates[q]=[SceneMoments(array[:,condition],codes) for condition in range(1,8)]
        dino[q]=np.stack([values[r['index']]['dino'] for r in members[q]])
        dino_common[q]=np.stack([values[r['index']]['dino_common'] for r in members[q]])
    del values
    print('BOOTSTRAP_READY',name,'scenes',len(scenes),'unique_draws',len(unique),'qualities',qualities,flush=True)
    fids=np.full((len(unique),len(qualities),7),np.nan,np.float64)
    distances=np.full((len(unique),len(qualities),7,2),np.nan,np.float64)
    common=np.full_like(distances,np.nan)
    checkpoint=RUN/'bootstrap'/f'{name}.progress.npz';completed=0
    identity=digest({'protocol':protocol_hash,'bootstrap':sha(Path(__file__)),
                     'statistics':sha(ROOT/'harmonizer_eval/statistics.py'),'name':name})
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as saved:
            assert str(saved['identity'])==identity and np.array_equal(saved['unique'],unique)
            completed=int(saved['completed']);assert 0<=completed<=len(unique)
            fids[:completed]=saved['fids'][:completed]
            distances[:completed]=saved['dino'][:completed];common[:completed]=saved['common'][:completed]
        print('BOOTSTRAP_RESUME',name,completed,flush=True)
    started=time.monotonic()
    for j,counts in enumerate(unique):
        if j<completed:continue
        xm,xc=x.moments(counts)
        distinct=set().union(*(gt_hash_by_scene[i] for i,c in enumerate(counts) if c))
        root=reference_sqrt(xc,min(2048,len(distinct)-1))
        record_counts=counts[codes]
        for k,q in enumerate(qualities):
            fids[j,k]=[from_moments(xm,xc,root,*condition.moments(counts)) for condition in candidates[q]]
            valid=np.isfinite(dino[q][:,0,0]);w=record_counts[valid]
            if w.sum():
                distances[j,k]=(dino[q][valid]*w[:,None,None]).sum(0)/w.sum()
                common[j,k]=(dino_common[q][valid]*w[:,None,None]).sum(0)/w.sum()
        if j%10==0 or j==len(unique)-1:
            print('BOOTSTRAP_PROGRESS',name,j+1,len(unique),time.monotonic()-started,flush=True)
        if (j+1)%25==0 or j==len(unique)-1:
            temporary=checkpoint.with_suffix('.part')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,identity=np.asarray(identity),unique=unique,completed=np.asarray(j+1),
                                    fids=fids,dino=distances,common=common)
            temporary.replace(checkpoint)
    fids=fids[inverse];distances=distances[inverse];common=common[inverse]
    temp=path.with_suffix('.part')
    with temp.open('wb') as f:
        np.savez_compressed(f,scenes=np.asarray(scenes),scene_draw_counts=draws,qualities=np.asarray(qualities),
                            order=np.asarray(['input',*(str(t) for t in GRID)]),fids=fids,dino=distances,dino_common=common)
    temp.replace(path)
    summary={'protocol_sha256':protocol_hash,'sha256':sha(path),'group':name,'qualities':qualities,
             'scenes':len(scenes),'logs':len({r['log_token'] for r in base}),'repeats':1000,'unique_draws':len(unique),
             'fid':{},'dino':{},'seconds':time.monotonic()-started}
    for k,q in enumerate(qualities):
        scores=fids[:,k]
        summary['fid'][q]={'minimum_share':minimum_shares(scores[:,1:]).tolist(),
            'score_ci':interval(scores),'delta_vs_input_ci':interval(scores[:,1:]-scores[:,:1]),
            'delta_vs250_ci':interval(scores[:,1:]-scores[:,3:4])}
        valid=np.isfinite(distances[:,k,0,0])
        if valid.any():
            ds=distances[valid,k]
            summary['dino'][q]={'score_ci':interval(ds),'minimum_share_camera_gt':minimum_shares(ds[:,1:,0]).tolist(),
                'delta_vs_input_camera_ci':interval(ds[:,1:,0]-ds[:,:1,0]),
                'delta_vs250_ci':interval(ds[:,1:]-ds[:,3:4]),'common_roi_score_ci':interval(common[valid,k])}
    if split=='test' and experiment in ('A','B') and not a_on_b:
        choice=read_json(RUN/'audit/selection_lock.json')['experiments'][experiment]
        order=['input',*GRID];a,b,c=[order.index(choice[t]) for t in ('a','b','c')]
        p=fids[:,qualities.index('production')];k=fids[:,qualities.index('5k')]
        effects={'E_prod':p[:,b]-p[:,a],'E_5k':k[:,a]-k[:,b],
                 'G_prod':p[:,c]-p[:,a],'G_5k':k[:,c]-k[:,b]}
        effects['G_mean']=(effects['G_prod']+effects['G_5k'])/2
        summary['fixed_validation_selection']={t:choice[t] for t in ('a','b','c')}
        summary['test_effect_ci']={name:interval(v) for name,v in effects.items()}
    save_json(receipt,summary)
    print('BOOTSTRAP_COMPLETE',name,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('group',type=int,choices=range(len(GROUPS)))
    p.add_argument('--a-on-b',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    run_group(a.group,a.a_on_b)


if __name__=='__main__':main()
