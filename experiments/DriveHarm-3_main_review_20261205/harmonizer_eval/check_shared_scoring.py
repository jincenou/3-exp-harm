"""Compare the generic scorer to already committed formal six-timestep outputs."""
import numpy as np
from .common import ROOT, RUN, lines, read_json, save_json, sha


def main():
    root=ROOT/'runs/shared_scoring_engineering_20261205'
    rows=lines(root/'manifest.jsonl');summary=read_json(root/'scores/summary.json')
    assert summary['status']=='complete'
    assert sha(root/'scores/features.npz')==summary['features_sha256']
    wanted={r['formal_index']:i for i,r in enumerate(rows)}
    errors={'features':0.,'dino':0.,'dino_common':0.};seen=set()
    with np.load(root/'scores/features.npz',allow_pickle=False) as scored:
        assert list(scored['ids'])==[r['id'] for r in rows]
        for p in (RUN/'features').glob('*/*.npz'):
            with np.load(p,allow_pickle=False) as original:
                indices=original['indices']
                if not (set(indices.tolist()) & set(wanted)):continue
                assert sha(p)==read_json(p.with_suffix('.json'))['sha256']
                arrays={k:original[k] for k in ('features','dino','dino_common','rgb_sha256')}
                for j,index in enumerate(indices):
                    if int(index) not in wanted:continue
                    i=wanted[int(index)];seen.add(int(index))
                    np.testing.assert_array_equal(scored['rgb_sha256'][i],arrays['rgb_sha256'][j,[0,1,4]])
                    for name in errors:
                        expected=arrays[name][j,[0,1,4] if name=='features' else [0,3]]
                        actual=scored[name][i]
                        np.testing.assert_allclose(actual,expected,atol=2.5e-5 if name=='features' else 1e-6,rtol=2e-5,equal_nan=True)
                        finite=np.isfinite(expected)
                        if finite.any():errors[name]=max(errors[name],float(np.abs(actual[finite]-expected[finite]).max()))
        assert seen==set(wanted)
        independent_errors={}
        for name,result in summary['groups'].items():
            selected=[i for i,r in enumerate(rows) if '/'.join((r['cohort'],r['split'],r['quality']))==name]
            if len(selected)<2:continue
            features=scored['features'][selected].astype(np.float64)
            x=features[:,0];a=x-x.mean(0);n=len(x);expected=[]
            for k in (1,2):
                y=features[:,k];b=y-y.mean(0)
                expected.append(np.square(x.mean(0)-y.mean(0)).sum()+
                    (np.square(a).sum()+np.square(b).sum()-2*np.linalg.svd(a@b.T,compute_uv=False).sum())/(n-1))
            np.testing.assert_allclose(result['fid'],expected,atol=5e-5,rtol=1e-6)
            independent_errors[name]=float(np.max(np.abs(np.asarray(result['fid'])-expected)))
    result={'status':'passed','purpose':'engineering parity, not formal model comparison',
        'records':len(rows),'all_rgb_hashes_equal':True,'max_absolute_error':errors,
        'independent_svd_fid_max_error':independent_errors,'score_summary_sha256':sha(root/'scores/summary.json'),
        'formal_protocol_sha256':sha(RUN/'protocol.json'),'manifest_sha256':sha(root/'manifest.jsonl')}
    save_json(root/'parity.json',result);print(result,flush=True)


if __name__=='__main__':main()
