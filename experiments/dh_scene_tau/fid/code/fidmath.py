"""Float64 pooled FID sufficient statistics; no averaging of image features."""
import hashlib, json, uuid
from pathlib import Path
import numpy as np
from scipy.linalg import eigh

ATOL=1e-3

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def digest(obj):
 return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.'+uuid.uuid4().hex+'.tmp')
 q.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)

def moment(x):
 x=np.asarray(x,dtype=np.float64)
 assert x.ndim==2 and len(x)>=2 and np.isfinite(x).all()
 mu=x.mean(0);c=x-mu
 return {'n':len(x),'mu':mu,'m2':c.T@c}

def merge(parts):
 assert parts
 n=sum(p['n'] for p in parts)
 mu=sum(p['mu']*p['n'] for p in parts)/n
 m2=np.zeros_like(parts[0]['m2'])
 for p in parts:
  delta=p['mu']-mu
  m2+=p['m2'];m2+=p['n']*np.outer(delta,delta)
 covariance=m2/(n-1);covariance=(covariance+covariance.T)*.5
 return {'n':n,'mu':mu,'sigma':covariance}

def covariance_root(cov):
 values,vectors=eigh((cov+cov.T)*.5,check_finite=False,driver='evd')
 scale=max(1,float(abs(values).max()));assert values.min()>=-1e-8*scale,float(values.min())
 # Only round-off below mathematical PSD support is clipped; no diagonal ridge.
 root=(vectors*np.sqrt(np.maximum(values,0)))@vectors.T
 return root,{'min_covariance_eigenvalue':float(values.min()),'negative_roundoff_eigenvalues':int((values<0).sum())}

def fid(a,b,b_root=None):
 assert a['n']>=2 and b['n']>=2
 if b_root is None:b_root,_=covariance_root(b['sigma'])
 matrix=b_root@a['sigma']@b_root;matrix=(matrix+matrix.T)*.5
 values=eigh(matrix,eigvals_only=True,check_finite=False,driver='evd')
 scale=max(1,float(abs(values).max()));assert values.min()>=-1e-8*scale,float(values.min())
 raw=float(np.sum((a['mu']-b['mu'])**2)+np.trace(a['sigma'])+np.trace(b['sigma'])-2*np.sqrt(np.maximum(values,0)).sum())
 assert np.isfinite(raw) and raw>=-ATOL,raw
 return {'fid':max(0,raw),'raw_fid':raw,'negative_roundoff_clamped':raw<0,
         'min_product_eigenvalue':float(values.min()),'n_output':a['n'],'n_gt':b['n']}

def gram(a,b):
 a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
 ma=a.mean(0);mb=b.mean(0)
 ac=(a-ma)/np.sqrt(len(a)-1);bc=(b-mb)/np.sqrt(len(b)-1)
 return float(((ma-mb)**2).sum()+(ac**2).sum()+(bc**2).sum()-2*np.linalg.svd(ac@bc.T,compute_uv=False).sum())

def self_test():
 fixture=np.sqrt(3/2)*np.array([[1,0],[-1,0],[0,1],[0,-1]],dtype=float)
 b=fixture*2+1;a_stat=merge([moment(fixture)]);b_stat=merge([moment(b)])
 assert abs(fid(a_stat,b_stat)['fid']-4)<1e-10
 assert abs(gram(fixture,b)-4)<1e-10
 rng=np.random.default_rng(51);x=rng.normal(size=(23,9));y=rng.normal(size=(23,9))
 merged=merge([moment(x[:7]),moment(x[7:])]);direct=merge([moment(x)])
 assert np.allclose(merged['mu'],direct['mu'],atol=1e-13) and np.allclose(merged['sigma'],direct['sigma'],atol=1e-13)
 f=fid(merged,merge([moment(y)]))['fid'];g=gram(x,y)
 assert abs(f-g)<1e-10
 assert abs(fid(merged,direct)['raw_fid'])<1e-10
 # Mixtures preserve each selected image, including repeated reference weights.
 mixed=np.concatenate([x[:7],y[7:]])
 combined=merge([moment(x[:7]),moment(y[7:])]);real=merge([moment(mixed)])
 assert np.allclose(combined['sigma'],real['sigma'],atol=1e-13)
 return {'status':'passed','analytical_fixture_fid':4,'sufficient_statistics_merge':'matches direct pooled covariance','symmetric_vs_independent_gram_error':abs(f-g),'self_and_policy_mixture':'passed'}
