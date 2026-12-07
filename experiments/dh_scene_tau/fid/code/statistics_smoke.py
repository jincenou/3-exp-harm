import json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from torch_fidelity.metric_fid import fid_statistics_to_metric

R=Path('/mnt/ojc/workplace2/dh_scene_tau/fid')
OLD=Path('/mnt/ojc/workplace2/dh_tau')
def stats(x):
 x=x.astype(np.float64);m=x.mean(0);x=x-m;return {'mu':m,'sigma':x.T@x/(len(x)-1)}
def root(c):
 vals,vec=eigh(c,check_finite=False,driver='evd');assert vals.min()>-1e-6
 return (vec*np.sqrt(np.maximum(vals,0)))@vec.T
def stable(a,b,r):
 c=r@a['sigma']@r;c=(c+c.T)*.5
 vals=eigh(c,eigvals_only=True,check_finite=False,driver='evd');assert vals.min()>-1e-6
 return float(np.sum((a['mu']-b['mu'])**2)+np.trace(a['sigma'])+np.trace(b['sigma'])-2*np.sqrt(np.maximum(vals,0)).sum())
tests=[]
gt=np.load(OLD/'runs/fid/features/test/gt.npz')['features'];out=np.load(OLD/'runs/fid/features/test/tau_250.npz')['features']
for n in [100,len(gt)]:
 a,b=stats(out[:n]),stats(gt[:n]);start=time.monotonic();r=root(b['sigma']);root_s=time.monotonic()-start
 start=time.monotonic();v=stable(a,b,r);stable_s=time.monotonic()-start
 start=time.monotonic();ref=fid_statistics_to_metric(a,b,verbose=False)['frechet_inception_distance'];standard_s=time.monotonic()-start
 assert abs(v-ref)<1e-3,(v,ref)
 tests.append({'n':n,'fid':v,'standard':ref,'absolute_error':abs(v-ref),'root_seconds':root_s,'symmetric_seconds':stable_s,'standard_seconds':standard_s})
 print(json.dumps(tests[-1]),flush=True)
R.joinpath('audit/statistics_smoke.json').write_text(json.dumps({'status':'passed','tests':tests},indent=2)+'\n')
