"""Compute paired set-level FID over matched scene bootstrap draws."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

from core import DOMAINS, EARLIER, HERE, ORDER, REPEATS, SEED, digest, json_load, json_save

SHARDS = 7


def scene_weights(scene_count, domain_index):
    rng = np.random.default_rng(np.random.SeedSequence((SEED, domain_index)))
    selected = rng.integers(scene_count, size=(REPEATS, scene_count))
    return np.stack([np.bincount(s, minlength=scene_count) for s in selected])


class PairedFID:
    def __init__(self, ref, gt_groups, candidates, torch):
        self.torch = torch
        self.ref_groups = gt_groups
        self.ref = torch.as_tensor(ref, device="cuda", dtype=torch.float64)
        self.candidates = torch.as_tensor(candidates, device="cuda", dtype=torch.float64)
        self.ref_norm = self.ref.square().sum(dim=-1)
        self.candidate_norm = self.candidates.square().sum(dim=-1)
        self.cross = self.ref @ self.candidates.transpose(1,2)

    def fids(self, counts):
        torch = self.torch
        n = int(np.sum(counts))
        assert n > 1
        ref_counts = np.bincount(self.ref_groups, counts, minlength=len(self.ref))
        idx_ref = np.flatnonzero(ref_counts)
        idx_y = np.flatnonzero(counts)
        ref_idx = torch.as_tensor(idx_ref, device="cuda")
        y_idx = torch.as_tensor(idx_y, device="cuda")
        cx = torch.as_tensor(ref_counts[idx_ref], device="cuda", dtype=torch.float64)
        cy = torch.as_tensor(counts[idx_y], device="cuda", dtype=torch.float64)
        wx, wy = cx / n, cy / n
        sx, sy = torch.sqrt(cx / (n-1)), torch.sqrt(cy / (n-1))

        xmean = wx @ self.ref[ref_idx]
        ymean = wy @ self.candidates[:, y_idx]
        differences = (xmean-ymean).square().sum(dim=-1)
        traces_x = (cx @ self.ref_norm[ref_idx] - n*xmean.square().sum()) / (n-1)
        traces_y = (self.candidate_norm[:, y_idx] @ cy - n*ymean.square().sum(dim=-1)) / (n-1)

        terms = []
        for gram in self.cross:
            block = gram[ref_idx[:,None], y_idx[None,:]]
            row = block @ wy
            col = wx @ block
            center = block - row[:, None] - col[None, :] + (wx @ row)
            weighted = center * sx[:, None] * sy[None, :]
            # The zero mode from weighted centering can be dropped exactly.
            eigs = torch.linalg.eigvalsh(weighted @ weighted.T)[1:]
            terms.append(eigs.clamp_min(0).sqrt().sum())
        result = (differences + traces_x + traces_y - 2*torch.stack(terms)).cpu().numpy()
        if not np.isfinite(result).all() or result.min() < -2e-5:
            raise ValueError(f"Invalid FID values {result}")
        return result.clip(0)


def direct_parity(ref, groups, candidates, counts, calculated, indices):
    # An independent implementation uses physically replicated samples and
    # direct SVD or the covariance expression without GT grouping.
    sys.path.insert(0, str(EARLIER))
    from fid_core import frechet_distance
    sys.path.pop(0)
    index = np.repeat(np.arange(len(counts)), counts)
    x = ref[groups[index]]
    for k in indices:
        direct = frechet_distance(x, candidates[k,index])
        np.testing.assert_allclose(calculated[k], direct, rtol=1e-6, atol=4e-5)
        print(f"PARITY {ORDER[k]} {len(index)} delta={abs(calculated[k]-direct):.9g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=int, choices=range(SHARDS))
    shard = parser.parse_args().shard
    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verify = json_load(HERE / "inputs_receipt.json")
    for j, (domain, (n, nscenes)) in enumerate(DOMAINS.items()):
        p = HERE / f"frozen-{domain}.npz"
        assert digest(p) == verify["arrays"][domain]
        save = HERE / "boots" / f"{domain}-{shard}.npz"
        receipt = save.with_suffix(".json")
        picks = np.arange(shard, REPEATS, SHARDS)
        if receipt.exists():
            state = json_load(receipt)
            assert state["sha256"] == digest(save) and state["runner_sha256"] == digest(Path(__file__))
            assert state["source"] == verify["arrays"][domain] and state["indices"] == picks.tolist()
            print(f"COMPLETE verified {domain} shard={shard}", flush=True)
            continue
        with np.load(p, allow_pickle=False) as file:
            assert list(file["order"]) == list(ORDER)
            x, ref_groups = file["ref"], file["ref_groups"]
            y, scenes = file["candidates"], file["scene_code"]
            expected_points = file["points"]
        assert len(scenes) == n and len(np.unique(scenes)) == nscenes and y.shape == (len(ORDER),n,2048)
        weight_rows = scene_weights(nscenes, j)
        solver = PairedFID(x, ref_groups, y, torch)
        print(f"READY FID {domain} shard={shard} {len(picks)} paired draws",flush=True)
        if shard == 0:
            point = solver.fids(np.ones(n,dtype=np.int64))
            np.testing.assert_allclose(point[:-1], expected_points, rtol=1e-6, atol=4e-5)
            direct_parity(x, ref_groups, y, np.ones(n,dtype=np.int64),point, [len(ORDER)-1])
            json_save(HERE / f"points-{domain}.json", dict(order=ORDER, values=point.tolist(),
                                                          prior_max_difference=float(np.max(np.abs(point[:-1]-expected_points)))))
        results = np.empty((len(picks),len(ORDER)),dtype=np.float64)
        started = time.monotonic()
        for position, idx in enumerate(picks):
            counts = weight_rows[idx][scenes]
            results[position] = solver.fids(counts)
            if shard==0 and position==0:
                direct_parity(x, ref_groups, y, counts, results[position], [0,len(ORDER)-1])
            if position==0 or (position+1)%16==0 or position+1==len(picks):
                print(f"PROGRESS {domain} shard={shard} {position+1}/{len(picks)} elapsed={time.monotonic()-started:.1f}s",flush=True)
        temp = save.with_suffix(".part")
        with temp.open("wb") as out:
            np.savez_compressed(out, order=np.asarray(ORDER), indices=picks, fids=results)
        temp.replace(save)
        json_save(receipt, dict(domain=domain, shard=shard, n=n, scenes=nscenes, indices=picks.tolist(),
                                sha256=digest(save), source=verify["arrays"][domain], runner_sha256=digest(Path(__file__))))
        del solver
        print(f"COMPLETE FID {domain} shard={shard}",flush=True)


if __name__ == "__main__":
    main()
