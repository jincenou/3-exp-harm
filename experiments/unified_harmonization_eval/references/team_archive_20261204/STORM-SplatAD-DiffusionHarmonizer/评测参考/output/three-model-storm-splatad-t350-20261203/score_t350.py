"""Extend the frozen paired evaluation with verified t=350 outputs."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np

from t350_common import (ASSET, CROPS, DINO, DOMAINS, EARLIER, EXPECTED, GRID, HERE,
                         MODELS, NATIVE, OLD_GRID, REFS, SCENE, SEED, SELECTION,
                         SHARDS, T, WH, assert_file, prediction_path, read,
                         record_path, rows, save, segments, sha)

assert_file(SCENE / "scene_bootstrap.py")
sys.path.insert(0, str(SCENE))
from core import ORDER as OLD_ORDER, REPEATS, SEED as BOOT_SEED
from scene_bootstrap import PairedFID, SHARDS as BOOT_SHARDS, scene_weights
from summarize import bootstrap_fid, paired_delta, read_structure, wins
sys.path.pop(0)

NEW_ORDER = tuple(f"{model}/{T}" for model in MODELS)
ORDER = OLD_ORDER + NEW_ORDER
COL = {name: i for i, name in enumerate(ORDER)}
RUNNER = Path(__file__).resolve()


def prepare():
    start = time.monotonic()
    assert (HERE / "INFER_EXIT").read_text().split()[-2:] == ["complete", "0"]
    for source in (ASSET / "receipts.json", SCENE / "inputs_receipt.json", CROPS):
        assert_file(source)
    selected = rows()
    positions = {r["id"]: i for i, r in enumerate(selected)}
    old_models = read(ASSET / "receipts.json")
    old_inputs = read(SCENE / "inputs_receipt.json")
    assert_file(SCENE / "RESULTS.json")
    old_results = read(SCENE / "RESULTS.json")
    assert old_inputs["selection_sha256"] == EXPECTED[SELECTION]
    fid = np.empty((len(MODELS), len(selected), 2048), dtype=np.float32)
    dino = np.empty((len(selected), len(MODELS), len(REFS)), dtype=np.float64)
    model_notes = {}
    runner_sha = sha(HERE / "infer_t350.py")
    for col, model in enumerate(MODELS):
        identity = old_models[model]["identity"]
        covered = np.zeros(len(selected), dtype=bool)
        blocks, worst, calls = {}, 0., 0
        for rank in range(SHARDS[model]):
            for i, cohort in enumerate(segments(selected, model, rank)):
                file = record_path(model, rank, i)
                receipt = read(file.with_suffix(".json"))
                ids = [r["id"] for r in cohort]
                index = np.asarray([positions[k] for k in ids])
                assert not covered[index].any()
                assert (receipt["model"], receipt["rank"], receipt["block"]) == (model, rank, i)
                assert receipt["ids"] == ids and tuple(receipt["wh"]) == WH and receipt["t"] == T
                assert receipt["denoiser_calls"] == len(ids) and receipt["runner_sha256"] == runner_sha
                assert receipt["selection_sha256"] == EXPECTED[SELECTION]
                assert receipt["crops_sha256"] == EXPECTED[CROPS]
                assert receipt["checkpoint"] == identity["weights"]
                assert receipt["metric_weights"] == identity["metric_weights"]
                assert receipt["feature_sha256"] == sha(file)
                with np.load(file, allow_pickle=False) as x:
                    assert list(x["ids"]) == ids
                    emb, scores, image_digests = x["fid"], x["dino"], x["image_sha256"]
                    assert emb.shape == (len(ids), 2048) and emb.dtype == fid.dtype
                    assert scores.shape == (len(ids), len(REFS)) and len(image_digests) == len(ids)
                    assert np.isfinite(emb).all() and np.isfinite(scores).all() and (scores >= 0).all()
                    for pos in {0, len(ids) - 1}:
                        assert sha(prediction_path(model, cohort[pos])) == image_digests[pos]
                    fid[col, index] = emb
                    dino[index, col] = scores
                covered[index] = True
                blocks[file.name] = receipt["feature_sha256"]
                calls += len(ids)
                worst = max(worst, receipt["max_baseline_dino_delta"])
        assert covered.all() and calls == len(selected)
        for domain, (n, _) in DOMAINS.items():
            expected_paths = {prediction_path(model, r) for r in selected if r["dataset"] == domain}
            image_dir = next(iter(expected_paths)).parent
            assert len(expected_paths) == n and set(image_dir.glob("*.png")) == expected_paths
        model_notes[model] = dict(identity=identity, calls=calls, blocks=blocks, max_baseline_dino_delta=worst)
        print(f"VERIFIED {model} {calls} t={T} outputs", flush=True)
    packed = {}
    for domain, (n, ns) in DOMAINS.items():
        keep = np.asarray([r["dataset"] == domain for r in selected])
        subset = [r for r, yes in zip(selected, keep, strict=True) if yes]
        names, codes = np.unique([r["scene"] for r in subset], return_inverse=True)
        assert len(subset) == n and len(names) == ns
        old_file = SCENE / f"frozen-{domain}.npz"
        assert sha(old_file) == old_inputs["arrays"][domain]
        with np.load(old_file, allow_pickle=False) as old:
            assert list(old["ids"]) == [r["id"] for r in subset]
            np.testing.assert_array_equal(old["scene_code"], codes)
            np.testing.assert_array_equal(old["scene_names"], names)
            ref, groups = old["ref"], old["ref_groups"]
        assert ref.shape == (old_results["domains"][domain]["unique_gt"], 2048)
        file = HERE / f"new-{domain}.npz"
        tmp = file.with_suffix(".part")
        with tmp.open("wb") as out:
            np.savez(out, y=fid[:, keep], dino=dino[keep], ref=ref, groups=groups,
                     codes=codes, ids=np.asarray([r["id"] for r in subset]))
        tmp.replace(file)
        packed[domain] = sha(file)
        print(f"FROZEN {domain} {n} frames {ns} scenes {len(ref)} unique real features", flush=True)
    save(HERE / "feature_receipt.json", dict(
        models=model_notes, frames_per_domain=dict(Counter(r["dataset"] for r in selected)),
        denoiser_calls=sum(m["calls"] for m in model_notes.values()), timesteps=[T], size_wh=WH,
        inference_seed=SEED, original_grid=OLD_GRID, frozen=packed, original_inputs=old_inputs,
        selection_sha256=EXPECTED[SELECTION], crop_sha256=EXPECTED[CROPS],
        old_result_sha256=EXPECTED[SCENE / "RESULTS.json"], elapsed_seconds=round(time.monotonic()-start, 2),
    ))


def parity(x, groups, y, counts, scores, columns):
    sys.path.insert(0, str(EARLIER))
    from fid_core import frechet_distance
    sys.path.pop(0)
    repeat = np.repeat(np.arange(len(counts)), counts)
    deltas = {}
    for col in columns:
        direct = frechet_distance(x[groups[repeat]], y[col, repeat])
        np.testing.assert_allclose(scores[col], direct, atol=4e-5, rtol=1e-6)
        deltas[NEW_ORDER[col]] = float(abs(scores[col] - direct))
    return deltas


def boot(shard):
    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    note = read(HERE / "feature_receipt.json")
    indices = np.arange(shard, REPEATS, BOOT_SHARDS)
    for j, (domain, (n, ns)) in enumerate(DOMAINS.items()):
        path = HERE / f"new-{domain}.npz"
        digest = note["frozen"][domain]
        assert sha(path) == digest
        result_path = HERE / "boots" / f"{domain}-{shard}.npz"
        receipt_path = result_path.with_suffix(".json")
        if receipt_path.exists():
            prior = read(receipt_path)
            assert prior["source"] == digest and prior["runner_sha256"] == sha(RUNNER)
            assert prior["sha256"] == sha(result_path) and prior["indices"] == indices.tolist()
            print(f"COMPLETE verified {domain}/{shard}", flush=True)
            continue
        with np.load(path, allow_pickle=False) as data:
            ref, groups, y, codes = (data[key] for key in ("ref", "groups", "y", "codes"))
        assert y.shape == (len(MODELS), n, 2048) and len(np.unique(codes)) == ns
        weights = scene_weights(ns, j)
        solver = PairedFID(ref, groups, y, torch)
        results = np.empty((len(indices), len(MODELS)), dtype=np.float64)
        started = time.monotonic()
        if shard == 0:
            unit = np.ones(n, dtype=np.int64)
            points = solver.fids(unit)
            point_parity = parity(ref, groups, y, unit, points, range(len(MODELS)))
        for k, draw in enumerate(indices):
            counts = weights[draw][codes]
            results[k] = solver.fids(counts)
            if k == 0 or (k + 1) % 20 == 0 or k + 1 == len(indices):
                print(f"PROGRESS {domain}/{shard} {k+1}/{len(indices)} elapsed={time.monotonic()-started:.1f}s", flush=True)
        if shard == 0:
            draw_parity = parity(ref, groups, y, weights[indices[0]][codes], results[0], [0])
            save(HERE / f"points-{domain}.json", dict(order=NEW_ORDER, values=points.tolist(),
                                                      point_parity=point_parity, draw_parity=draw_parity))
        tmp = result_path.with_suffix(".part")
        with tmp.open("wb") as out:
            np.savez_compressed(out, indices=indices, fids=results, order=np.asarray(NEW_ORDER))
        tmp.replace(result_path)
        save(receipt_path, dict(domain=domain, shard=shard, indices=indices.tolist(),
                                n=n, scenes=ns, source=digest, sha256=sha(result_path),
                                runner_sha256=sha(RUNNER)))
        del solver
        print(f"COMPLETE {domain}/{shard}", flush=True)


def read_boot(domain, source):
    gathered = np.full((REPEATS, len(NEW_ORDER)), np.nan, dtype=np.float64)
    receipts = {}
    for shard in range(BOOT_SHARDS):
        path = HERE / "boots" / f"{domain}-{shard}.npz"
        note = read(path.with_suffix(".json"))
        assert note["sha256"] == sha(path) and note["source"] == source
        assert note["runner_sha256"] == sha(RUNNER) and note["domain"] == domain and note["shard"] == shard
        want = np.arange(shard, REPEATS, BOOT_SHARDS)
        with np.load(path, allow_pickle=False) as block:
            np.testing.assert_array_equal(block["indices"], want)
            assert block["indices"].tolist() == note["indices"] and list(block["order"]) == list(NEW_ORDER)
            assert np.isnan(gathered[want]).all()
            gathered[want] = block["fids"]
        receipts[path.name] = note["sha256"]
    point_path = HERE / f"points-{domain}.json"
    point_note = read(point_path)
    assert point_note["order"] == list(NEW_ORDER) and np.isfinite(gathered).all()
    assert set(point_note["point_parity"]) == set(NEW_ORDER)
    receipts[point_path.name] = sha(point_path)
    return gathered, np.asarray(point_note["values"], dtype=np.float64), receipts


def old_points(metric):
    return np.array([
        metric["unchanged"],
        *(metric["methods"][m]["by_t"][str(t)] for m in MODELS for t in OLD_GRID),
        metric["methods"]["DiFix"]["default_score"],
    ], dtype=np.float64)


def method_stats(draws, point, scores=None):
    assert draws.shape == (REPEATS, len(ORDER)) and len(point) == len(ORDER)
    assert np.isfinite(draws).all() and np.isfinite(point).all()
    methods = {}
    for model, t0 in NATIVE.items():
        by_t = {str(t): COL[f"{model}/{t}"] for t in GRID}
        indices = list(by_t.values())
        native = COL[f"{model}/{t0}"]
        method = dict(
            by_t={t: float(point[k]) for t, k in by_t.items()},
            winner_t=GRID[int(np.argmin(point[indices]))], grid_lowest=wins(draws[:, indices]),
            default_t=t0, default_score=float(point[native]),
            delta_vs_default={t: paired_delta(point[k], point[native], draws[:, k], draws[:, native])
                              for t, k in by_t.items()},
            delta_vs_unchanged={t: paired_delta(point[k], point[0], draws[:, k], draws[:, 0])
                                for t, k in by_t.items()},
        )
        if scores is not None:
            method["per_image_lowest"] = wins(scores[:, indices])
        methods[model] = method
    return dict(unchanged=float(point[0]), methods=methods)


def structure(values, codes, ns, domain_idx, previous_metrics):
    weights = scene_weights(ns, domain_idx)
    counts = np.bincount(codes, minlength=ns)
    sums = np.zeros((ns, len(ORDER), len(REFS)), dtype=np.float64)
    np.add.at(sums, codes, values)
    draw = (weights @ sums.reshape(ns, -1)).reshape(REPEATS, len(ORDER), len(REFS))
    draw /= (weights @ counts)[:, None, None]
    points = values.mean(axis=0)
    output = {}
    for j, ref in enumerate(REFS):
        prior = old_points(previous_metrics[ref])
        np.testing.assert_allclose(points[:len(OLD_ORDER), j], prior, rtol=1e-12, atol=1e-14)
        points[:len(OLD_ORDER), j] = prior
        output[ref] = method_stats(draw[:, :, j], points[:, j], values[:, :, j])
    return output


def summarize():
    start = time.monotonic()
    assert (HERE / "BOOT_EXIT").read_text().split()[-2:] == ["complete", "0"]
    for source in (SCENE / "RESULTS.json", SCENE / "analysis_receipt.json", ASSET / "RESULTS.json", DINO):
        assert_file(source)
    previous = read(SCENE / "RESULTS.json")
    previous_receipts = read(SCENE / "analysis_receipt.json")
    previous_assets = read(ASSET / "RESULTS.json")
    note_path = HERE / "feature_receipt.json"
    note = read(note_path)
    assert previous["status"] == "complete" and previous["timesteps"] == list(OLD_GRID)
    assert previous["scene_repeats"] == REPEATS and previous["seed"] == BOOT_SEED
    assert previous["analysis_receipt_sha256"] == EXPECTED[SCENE / "analysis_receipt.json"]
    selected = rows()
    old_dino, anchor_digests = read_structure(selected, previous_assets, EXPECTED[DINO])
    assert anchor_digests == previous_receipts["native_asset_structure_shards"]
    domains, bootstrap_receipts = {}, {}
    for j, (domain, (n, ns)) in enumerate(DOMAINS.items()):
        old = previous["domains"][domain]
        keep = np.asarray([r["dataset"] == domain for r in selected])
        path = HERE / f"new-{domain}.npz"
        assert sha(path) == note["frozen"][domain] and n == sum(keep)
        with np.load(path, allow_pickle=False) as data:
            codes, new_dino = data["codes"], data["dino"]
            assert list(data["ids"]) == [r["id"] for r, yes in zip(selected, keep, strict=True) if yes]
        prior_fid = old_points(old["whole_fid"])
        old_draws, old_fid, old_boot = bootstrap_fid(domain, prior_fid[:-1], note["original_inputs"]["arrays"][domain])
        assert old_boot == previous_receipts["hashed_bootstrap_files"][domain]
        np.testing.assert_array_equal(old_fid, prior_fid)
        new_draws, new_fid, new_boot = read_boot(domain, note["frozen"][domain])
        fid = method_stats(np.concatenate((old_draws, new_draws), axis=1), np.concatenate((old_fid, new_fid)))
        dino = structure(np.concatenate((old_dino[keep], new_dino), axis=1), codes, ns, j, old["asset_dino"])
        domains[domain] = dict(frames=n, scenes=ns, real_gt=old["real_gt"], unique_gt=old["unique_gt"],
                               whole_fid=fid, asset_dino=dino)
        bootstrap_receipts[domain] = new_boot
        print(f"VERIFIED {domain} {n} paired images, all {REPEATS} scene draws, all {len(GRID)} points per model",
              flush=True)
    save(HERE / "analysis_receipt.json", dict(
        feature_receipt_sha256=sha(note_path), previous_result_sha256=EXPECTED[SCENE / "RESULTS.json"],
        previous_receipt_sha256=EXPECTED[SCENE / "analysis_receipt.json"],
        previous_bootstrap=previous_receipts["hashed_bootstrap_files"], new_bootstrap=bootstrap_receipts,
        runner_sha256=sha(RUNNER), original_solver_sha256=EXPECTED[SCENE / "scene_bootstrap.py"],
    ))
    save(HERE / "RESULTS.json", dict(
        status="complete", cohort_frames=len(selected), timesteps=GRID, size_wh=WH, denoising_steps=1,
        new_denoiser_calls=note["denoiser_calls"], model_default_timesteps=NATIVE, scene_repeats=REPEATS,
        seed=BOOT_SEED, bootstrap_rule=previous["bootstrap_rule"],
        interval_rule="Paired scene percentile intervals for each candidate minus the same model's official fixed timestep or the unchanged input.",
        previous_result_sha256=EXPECTED[SCENE / "RESULTS.json"], domains=domains,
        analysis_receipt_sha256=sha(HERE / "analysis_receipt.json"), remote_directory=str(HERE),
        elapsed_seconds=round(time.monotonic()-start, 2),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    job = commands.add_parser("boot")
    job.add_argument("shard", type=int, choices=range(BOOT_SHARDS))
    commands.add_parser("summarize")
    args = parser.parse_args()
    if args.command == "boot":
        boot(args.shard)
    else:
        {"prepare": prepare, "summarize": summarize}[args.command]()
