"""Exact weighted set FID and record-weighted paired scene resampling."""
import numpy as np
import torch


def covariance(values,counts):
    n=counts.sum()
    if n<=1:raise ValueError('FID needs at least two weighted observations')
    mean=(counts[:,None]*values).sum(0)/n
    centered=values-mean
    cov=(centered.T*counts)@centered/(n-1)
    return mean,(cov+cov.T)*.5


def reference_sqrt(cov,rank=None):
    eigen,vectors=torch.linalg.eigh(cov)
    if eigen.min() < -1e-7*max(1.,float(eigen.abs().max())):
        raise ValueError('Invalid covariance eigenvalues')
    if rank is not None:
        # Exact sample rank bound, not an embedding truncation or approximate FID.
        rank=min(rank,cov.shape[0])
        if rank<=0:return vectors[:,:0]
        eigen,vectors=eigen[-rank:],vectors[:,-rank:]
    return vectors*eigen.clamp_min(0).sqrt()


def from_moments(xmean,xcov,root,ymean,ycov):
    middle=root.T@ycov@root
    eigen=torch.linalg.eigvalsh((middle+middle.T)*.5)
    value=(xmean-ymean).square().sum()+xcov.trace()+ycov.trace()-2*eigen.clamp_min(0).sqrt().sum()
    result=float(value)
    if not np.isfinite(result) or result < -1e-4:raise ValueError(f'Invalid FID {result}')
    return max(0.,result)


def fid(ref,candidates,counts=None,device='cuda'):
    x=torch.as_tensor(ref,device=device,dtype=torch.float64)
    y=torch.as_tensor(candidates,device=device,dtype=torch.float64)
    w=torch.ones(len(x),device=device,dtype=torch.float64) if counts is None else torch.as_tensor(counts,device=device,dtype=torch.float64)
    xm,xc=covariance(x,w)
    rank=min(int((w>0).sum())-1,x.shape[1])
    root=reference_sqrt(xc,rank)
    return np.asarray([from_moments(xm,xc,root,*covariance(v,w)) for v in y])


def scene_weights(scene_count,group_index,repeats=1000):
    rng=np.random.default_rng(np.random.SeedSequence((20261203,group_index)))
    draws=rng.integers(scene_count,size=(repeats,scene_count))
    return np.stack([np.bincount(d,minlength=scene_count) for d in draws])


def select(values,grid=(150,200,250,300,350,400)):
    best=min(values)
    return min((t for t,v in zip(grid,values) if abs(v-best)<=1e-10),key=lambda t:(abs(t-250),t))


def minimum_shares(scores):
    wins=np.abs(scores-scores.min(axis=-1,keepdims=True))<=1e-10
    return (wins/wins.sum(axis=-1,keepdims=True)).mean(0)


def interval(values):
    return np.percentile(values,[2.5,97.5],axis=0).tolist()


class SceneMoments:
    """Sufficient statistics preserve all integer multiplicities and ddof=1."""
    def __init__(self,values,scene_codes,device='cuda'):
        values=torch.as_tensor(values,device=device,dtype=torch.float64)
        self.n=[];self.sums=[];self.seconds=[]
        for code in range(int(np.max(scene_codes))+1):
            part=values[np.flatnonzero(scene_codes==code)]
            self.n.append(len(part));self.sums.append(part.sum(0));self.seconds.append(part.T@part)
        self.n=torch.tensor(self.n,device=device,dtype=torch.float64)
        self.sums=torch.stack(self.sums);self.seconds=torch.stack(self.seconds)
    def moments(self,counts):
        w=torch.as_tensor(counts,device=self.n.device,dtype=torch.float64)
        n=w@self.n;mean=(w@self.sums)/n
        second=torch.einsum('s,sij->ij',w,self.seconds)
        cov=(second-n*torch.outer(mean,mean))/(n-1)
        return mean,(cov+cov.T)*.5


def parity():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(12,32));y=rng.normal(size=(3,12,32))
    x[3]=x[0];w=np.array([1,2,0,3,1,0,2,1,3,1,1,2]);idx=np.repeat(np.arange(12),w)
    calculated=fid(x,y,w,device='cpu');direct=[]
    a=x[idx]-x[idx].mean(0)
    for sample in y:
        b=sample[idx]-sample[idx].mean(0)
        direct.append(np.square(x[idx].mean(0)-sample[idx].mean(0)).sum()+
            (np.square(a).sum()+np.square(b).sum()-2*np.linalg.svd(a@b.T,compute_uv=False).sum())/(len(idx)-1))
    np.testing.assert_allclose(calculated,direct,atol=4e-5,rtol=1e-6)
    codes=np.repeat(np.arange(3),4);moments=SceneMoments(x,codes,device='cpu');counts=np.array([2,0,1])
    actual=moments.moments(counts);expected=covariance(torch.tensor(x),torch.tensor(counts[codes],dtype=torch.float64))
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    return {'weighted_fid_max_abs':float(np.abs(calculated-direct).max()),'scene_moments_parity':True}


if __name__=='__main__':print(parity())
