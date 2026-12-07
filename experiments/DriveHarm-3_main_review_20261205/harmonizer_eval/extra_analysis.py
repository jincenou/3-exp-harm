"""Fixed-choice structure effects, paired A/B contrasts and existing-label sensitivity."""
from collections import Counter
import numpy as np
import torch
from .common import *
from .analyze import load_arrays,curve
from .statistics import interval,minimum_shares,select


def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    rows,values=load_arrays();assert len(values)==len(rows)
    points=read_json(RUN/'reports/point_curves.json')
    choice=read_json(RUN/'audit/selection_lock.json')['experiments']
    semantic={'retained_in_primary':True,'selection_lock_unchanged':True,'counts':{},'clean_curves':{}}
    for split in ('all','val','test','train'):
        subset=[r for r in rows if r['experiment']=='B' and (split=='all' or r['split']==split)]
        semantic['counts'][split]=dict(Counter(('flagged' if r.get('prior_semantic_exclusion') else 'clean')+'/'+r['quality'] for r in subset))
        semantic['clean_curves'][split]={q:curve([r for r in subset if r['quality']==q and not r.get('prior_semantic_exclusion')],values) for q in ('production','5k')}
    save_json(RUN/'reports/semantic_sensitivity.json',semantic)
    preferences={}
    for group,data in points.items():
        preferences[group]={}
        for q,d in data.items():
            f=np.asarray(d['fid'][1:]);ties=[t for t,v in zip(GRID,f) if abs(v-f.min())<=1e-10]
            preferences[group][q]={'minimum_fid_timesteps':ties,'selected_descriptive_minimum':select(f)}
        if set(data)=={'production','5k'}:
            delta=data['5k']['lowest_timestep']-data['production']['lowest_timestep']
            preferences[group]['shift_5k_minus_production']={'signed_timestep':delta,'absolute_timestep':abs(delta),'signed_grid_steps':delta//50}
    save_json(RUN/'reports/preference_shifts.json',preferences)
    effects={};order=['input',*GRID];policy={};shifts={}
    for ex in ('A','B'):
        c=choice[ex];a,b,common=[order.index(c[k]) for k in ('a','b','c')]
        effects[ex]={}
        with np.load(RUN/'bootstrap'/f'{ex}_test.npz',allow_pickle=False) as raw:
            quality=list(raw['qualities'])
            f=raw['fids'];p=f[:,quality.index('production')];k=f[:,quality.index('5k')]
            pd=np.asarray(points[ex+'/test']['production']['fid']);kd=np.asarray(points[ex+'/test']['5k']['fid'])
            selected=(pd[a]+kd[b])/2;common_value=(pd[common]+kd[common])/2
            policy[ex]={'a':c['a'],'b':c['b'],'c':c['c'],
                'score_table':{q:{label:float(v[i]) for label,i in [('a',a),('b',b),('c',common),('250',3),('input',0)]} for q,v in [('production',pd),('5k',kd)]},
                'equal_quality_fid_selected':float(selected),'equal_quality_fid_common':float(common_value),
                'gain_vs250':float((pd[3]+kd[3])/2-selected),'gain_vs250_ci':interval((p[:,3]-p[:,a]+k[:,3]-k[:,b])/2),
                'gain_vs_input':float((pd[0]+kd[0])/2-selected),'gain_vs_input_ci':interval((p[:,0]-p[:,a]+k[:,0]-k[:,b])/2),
                'relative_gain_vs_common_percent':float(100*(common_value-selected)/common_value)}
            for metric in ('dino','dino_common'):
                data=raw[metric];valid=np.isfinite(data[:,quality.index('production'),0,0])
                if not valid.any():continue
                p=data[valid,quality.index('production')];k=data[valid,quality.index('5k')]
                pd=np.asarray(points[ex+'/test']['production'][metric]);kd=np.asarray(points[ex+'/test']['5k'][metric])
                boot={'E_prod':p[:,b]-p[:,a],'E_5k':k[:,a]-k[:,b],
                      'G_prod':p[:,common]-p[:,a],'G_5k':k[:,common]-k[:,b]}
                point={'E_prod':pd[b]-pd[a],'E_5k':kd[a]-kd[b],
                       'G_prod':pd[common]-pd[a],'G_5k':kd[common]-kd[b]}
                boot['G_mean']=(boot['G_prod']+boot['G_5k'])/2;point['G_mean']=(point['G_prod']+point['G_5k'])/2
                effects[ex][metric]={'reference_order':['camera_gt','composite_input'],
                                    'point':{k:v.tolist() for k,v in point.items()},'ci':{k:interval(v) for k,v in boot.items()}}
    save_json(RUN/'reports/fixed_choice_dino_effects.json',effects)
    save_json(RUN/'reports/test_policy_diagnostics.json',policy)
    for ex in ('A','B'):
        for split in ('all','val','test'):
            with np.load(RUN/'bootstrap'/f'{ex}_{split}.npz',allow_pickle=False) as raw:
                f=raw['fids'];quality=list(raw['qualities'])
                prod=np.array([select(v[1:]) for v in f[:,quality.index('production')]])
                low=np.array([select(v[1:]) for v in f[:,quality.index('5k')]])
                delta=low-prod
                shifts[ex+'/'+split]={'tie_rule':'nearest250 then lower; descriptive bootstrap reselection only',
                    'different_minimum_fraction':float((delta!=0).mean()),'signed_timestep_shift_frequency':{str(d):float((delta==d).mean()) for d in sorted(set(delta))}}
    save_json(RUN/'reports/bootstrap_preference_shifts.json',shifts)
    paired={}
    for split in ('all','val','test'):
        with np.load(RUN/'bootstrap'/f'A_on_B_{split}.npz',allow_pickle=False) as a, np.load(RUN/'bootstrap'/f'B_{split}.npz',allow_pickle=False) as b:
            assert np.array_equal(a['scene_draw_counts'],b['scene_draw_counts'])
            assert np.array_equal(a['scenes'],b['scenes']) and np.array_equal(a['qualities'],b['qualities'])
            delta=b['fids']-a['fids'];gain_change=(b['fids'][:,:,:1]-b['fids'])-(a['fids'][:,:,:1]-a['fids'])
            paired[split]={}
            for j,q in enumerate(a['qualities']):
                ap=np.asarray(points['A_on_B/'+split][q]['fid']);bp=np.asarray(points['B/'+split][q]['fid'])
                paired[split][str(q)]={'order':order,'fid_B_minus_A_on_B':(bp-ap).tolist(),
                    'fid_B_minus_A_on_B_ci':interval(delta[:,j]),'input_improvement_B_minus_A_on_B':((bp[0]-bp)-(ap[0]-ap)).tolist(),
                    'input_improvement_B_minus_A_on_B_ci':interval(gain_change[:,j]),
                    'A_on_B_minimum_share':minimum_shares(a['fids'][:,j,1:]).tolist()}
    save_json(RUN/'reports/A_on_B_paired_contrasts.json',paired)
    print('EXTRA_ANALYSIS_COMPLETE',flush=True)


if __name__=='__main__':main()
