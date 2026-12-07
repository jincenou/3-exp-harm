"""Synthetic feature/DINO routing and exact weighted-policy FID checks."""
import numpy as np
from .common import ROOT, save_json, sha
from .environment_policy_eval import prepare_job, timestep
from .statistics import fid


def main():
    choice={'global':300,'quality':{'production':350,'5k':200},
            'class':{'day_rain_wet':250,'day_ordinary':400},
            'quality_class':{'production':{'day_rain_wet':150,'day_ordinary':350},
                             '5k':{'day_rain_wet':400,'day_ordinary':200}}}
    choice['class']['night']=300
    for q in ('production','5k'):choice['quality_class'][q]['night']=300
    lock={'experiments':{'A':{'choices':choice}}};rows=[];values={};rng=np.random.default_rng(156)
    gt=rng.normal(size=(4,12)).astype(np.float32)
    for qi,q in enumerate(('production','5k')):
        for i in range(4):
            idx=qi*4+i
            rows.append({'index':idx,'experiment':'A','split':'test','quality':q,'key':str(i),
                         'class_id':'day_rain_wet' if i%2==0 else 'day_ordinary',
                         'intersection_boundary_distance_m':2.,'scene':str(i//2)})
            f=rng.normal(size=(8,12)).astype(np.float32);f[0]=gt[i]
            d=np.arange(14,dtype=np.float32).reshape(7,2)+idx*100
            values[idx]={'features':f,'dino':d,'dino_common':d+1000,'rgb_sha256':['same-'+str(i)]}
    _,members,x,candidates,dino,common,picks=prepare_job('A_test',rows,values,lock)
    # Explicit expected columns: GT=0,input=1,t150=2,...,t400=7.
    expected={'production':[2,6,2,6],'5k':[7,3,7,3]}
    max_error=0.
    for q,cols in expected.items():
        direct=np.stack([values[r['index']]['features'][col] for r,col in zip(members[q],cols)])
        np.testing.assert_array_equal(candidates[q][3],direct)
        np.testing.assert_array_equal(dino[q][3],np.stack([values[r['index']]['dino'][col-1] for r,col in zip(members[q],cols)]))
        np.testing.assert_array_equal(common[q][3],dino[q][3]+1000)
        weights=np.array([2,2,0,0]);ids=np.repeat(np.arange(4),weights)
        a=x[ids].astype(np.float64);b=direct[ids].astype(np.float64);ac=a-a.mean(0);bc=b-b.mean(0)
        independent=np.square(a.mean(0)-b.mean(0)).sum()+(np.square(ac).sum()+np.square(bc).sum()-2*np.linalg.svd(ac@bc.T,compute_uv=False).sum())/(len(ids)-1)
        calculated=fid(x,direct[None],weights,device='cpu')[0]
        max_error=max(max_error,abs(calculated-independent))
        np.testing.assert_allclose(calculated,independent,atol=1e-5,rtol=1e-6)
    assert timestep(choice,'quality','production','unknown')==350
    assert timestep(choice,'class','production','unknown')==300
    assert timestep(choice,'quality_class','production','unknown')==300
    assert timestep(choice,'quality_class','production','night')==300
    assert timestep(choice,'class','5k','night')==300
    out=ROOT/'runs/scene_type_512x288_20261205/versions/environment_conditions_v1/engineering'
    save_json(out/'policy_parity.json',{'status':'passed','synthetic_only':True,'real_branch_scores_accessed':False,
        'routing':'explicit hand-selected feature and DINO columns for both qualities; unknown fallbacks checked',
        'weighted_fid_independent_svd_max_abs':max_error,
        'sources':{n:sha(ROOT/'harmonizer_eval'/n) for n in ['environment_policy_eval.py','environment_policy_check.py','statistics.py']}})
    print('SCENE_POLICY_ENGINEERING_PARITY_PASSED',max_error,flush=True)


if __name__=='__main__':main()
