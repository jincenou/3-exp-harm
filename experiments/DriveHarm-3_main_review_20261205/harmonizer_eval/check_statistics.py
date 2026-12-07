"""Real-feature independent FID check and bounded timing measurement."""
import time
import numpy as np
import torch
from .common import RUN, save_json
from .statistics import fid, reference_sqrt, from_moments, covariance, parity


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = sorted((RUN / 'features/val').glob('*.npz'))[:4]
    arrays = []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            arrays.append(f['features'])
    a = np.concatenate(arrays).astype(np.float64)
    weights = np.arange(len(a)) % 3
    ids = np.repeat(np.arange(len(a)), weights)
    x = a[:, 0]
    ys = a[:, [1, 4, 7]].transpose(1, 0, 2)
    start = time.monotonic()
    actual = fid(x, ys, weights)
    elapsed = time.monotonic() - start
    direct = []
    xc = x[ids] - x[ids].mean(0)
    for y in ys:
        yc = y[ids] - y[ids].mean(0)
        direct.append(np.square(x[ids].mean(0)-y[ids].mean(0)).sum() +
                      (np.square(xc).sum()+np.square(yc).sum()-
                       2*np.linalg.svd(xc@yc.T, compute_uv=False).sum())/(len(ids)-1))
    np.testing.assert_allclose(actual, direct, atol=4e-5, rtol=1e-6)
    # Full rank performance probe only: regularization is NEVER used for reported FID.
    tensor = torch.as_tensor(x, device='cuda', dtype=torch.float64)
    mean, cov = covariance(tensor, torch.ones(len(x), device='cuda', dtype=torch.float64))
    cov = cov + torch.eye(2048, device='cuda', dtype=torch.float64)*.01
    torch.cuda.synchronize()
    start = time.monotonic()
    root = reference_sqrt(cov)
    torch.cuda.synchronize()
    root_seconds = time.monotonic()-start
    start = time.monotonic()
    probe = from_moments(mean, cov, root, mean+.001, cov)
    torch.cuda.synchronize()
    result = {'real_feature_records': len(a), 'weighted_real_fid': actual.tolist(),
              'independent_svd_fid': direct, 'max_absolute_error': float(np.max(np.abs(actual-direct))),
              'real_low_rank_seconds': elapsed, 'synthetic_full_rank_root_seconds': root_seconds,
              'synthetic_full_rank_candidate_seconds': time.monotonic()-start,
              'synthetic_probe_fid': probe, 'random_parity': parity()}
    save_json(RUN/'audit/statistical_validation.json', result)
    print(result, flush=True)


if __name__ == '__main__': main()
