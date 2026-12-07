"""Generate only t=350 with the verified one-step model wrappers."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import time

import numpy as np

from t350_common import (ASSET, CROPS, DINO, DOMAINS, EARLIER, EXPECTED, HERE, MODELS,
                         OLD_GRID, SEED, SELECTION, SHARDS, T, WH, assert_file, json_lines,
                         prediction_path, read, record_path, rows, save, segments, sha)

for file in (ASSET/"asset_sweep.py", EARLIER/"sweep_full.py", CROPS, DINO, ASSET/"receipts.json"):
    assert_file(file)
sys.path.insert(0, str(ASSET))
import asset_sweep as legacy
sys.path.pop(0)

FEATURE_BATCH = 7


def save_png(image, model, row):
    assert image.mode == "RGB" and image.size == WH
    path = prediction_path(model, row)
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    data = buffer.getvalue()
    temp = path.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(path)
    return sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    model, rank = args.model, args.rank
    assert 0 <= rank < SHARDS[model]
    selected = rows()
    crops = {r["id"]:tuple(r["box"]) for r in json_lines(CROPS)}
    baselines = {r["id"]:r["uncorrected_vs_camera_gt"] for r in json_lines(DINO)}
    assert set(crops) == set(baselines) == {r["id"] for r in selected}
    orig = read(ASSET/"receipts.json")[model]
    old_blocks = {x["block"]: x for x in orig["blocks"]}
    expected_fid_id = {k:v for k,v in orig["identity"]["metric_weights"].items() if "inception" in k}
    expected_dino_id = {k:v for k,v in orig["identity"]["metric_weights"].items() if k not in expected_fid_id}
    runner_sha = sha(Path(__file__))
    todo = []
    for block, rr in enumerate(segments(selected, model, rank)):
        path = record_path(model, rank, block)
        receipt = path.with_suffix(".json")
        if receipt.exists():
            item = read(receipt)
            assert item["ids"] == [r["id"] for r in rr]
            assert item["t"] == T and item["runner_sha256"] == runner_sha and item["feature_sha256"] == sha(path)
        else:
            todo.append((block, rr))
    if not todo:
        print(f"COMPLETE verified {model}/{rank}", flush=True)
        return

    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print(f"LOADING {model}/{rank} single t={T}", flush=True)
    # Reuse the exact publication checkpoint, VAE, scheduler and hook-verified
    # denoiser path. Restrict the wrapper's runtime candidate tuple in memory.
    stages = legacy.load_predictor.__globals__
    assert tuple(stages["GRID"]) == OLD_GRID
    stages["GRID"] = (T,)
    predict, weights, net_hook = legacy.load_predictor(torch, model)
    encode, fid_id = legacy.fid_metric(torch)
    compare, dino_id, dino_hook = legacy.dino_metric(torch)
    assert weights == orig["identity"]["weights"] and weights["train_updates"] == 0
    assert fid_id == expected_fid_id and dino_id == expected_dino_id
    for domain in DOMAINS:
        (HERE/"predictions"/model.lower()/domain/f"t{T}").mkdir(exist_ok=True, parents=True)
    print(f"READY {model}/{rank} single t={T}", flush=True)
    first = True

    try:
        with torch.inference_mode():
            for block, part in todo:
                start = time.monotonic()
                ids = [r["id"] for r in part]
                fid, scores, hashes = [], [], []
                checkpoint_baseline_error = 0.
                compare_reference = True
                for k in range(0, len(part), FEATURE_BATCH):
                    batch = part[k:k+FEATURE_BATCH]
                    predicted = []
                    for row in batch:
                        source, camera = (legacy.staged(row, key) for key in ("input", "gt"))
                        (image,) = predict(source)
                        result, baseline = compare([camera, source, image], crops[row["id"]], parity_check=first)
                        first = False
                        expected = baselines[row["id"]]
                        assert abs(baseline-expected) <= 2e-7 + 3e-5*abs(expected), row["id"]
                        checkpoint_baseline_error = max(checkpoint_baseline_error, abs(baseline-expected))
                        if compare_reference:
                            prev = ASSET/"features"/record_path(model, rank, block).name
                            assert sha(prev) == old_blocks[prev.stem]["feature_sha256"]
                            with np.load(prev, allow_pickle=False) as data:
                                assert list(data["ids"]) == ids
                                test = encode([camera, source, *([image]*5)])[:2]
                                np.testing.assert_allclose(test, data["features"][0,:2], atol=2e-5, rtol=2e-5)
                            compare_reference = False
                        scores.append(result[0])
                        hashes.append(save_png(image, model, row))
                        predicted.append(image)
                    fid.append(encode(predicted + [predicted[-1]]*(FEATURE_BATCH-len(predicted)))[:len(predicted)])
                    if k == 0 or (k//FEATURE_BATCH+1) % 5 == 0:
                        print(f"PROGRESS {model}/{rank}/{block} {k+len(batch)}/{len(part)} elapsed={time.monotonic()-start:.1f}s", flush=True)
                x, ds = np.concatenate(fid), np.stack(scores)
                assert x.shape == (len(ids),2048) and ds.shape == (len(ids),2)
                assert np.isfinite(x).all() and np.isfinite(ds).all()
                path = record_path(model, rank, block)
                temp = path.with_suffix(".part")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, ids=np.array(ids), fid=x, dino=ds, image_sha256=np.array(hashes))
                temp.replace(path)
                save(path.with_suffix(".json"), dict(
                    model=model, rank=rank, block=block, ids=ids, t=T, wh=WH, denoiser_calls=len(ids),
                    feature_sha256=sha(path), selection_sha256=EXPECTED[SELECTION], crops_sha256=EXPECTED[CROPS],
                    runner_sha256=runner_sha, checkpoint=weights, metric_weights=fid_id | dino_id,
                    max_baseline_dino_delta=checkpoint_baseline_error,
                ))
                print(f"BLOCK {model}/{rank}/{block} {len(ids)} images elapsed={time.monotonic()-start:.1f}s", flush=True)
    finally:
        net_hook.remove()
        dino_hook.remove()
    print(f"COMPLETE {model}/{rank} t={T}", flush=True)


if __name__ == "__main__":
    main()
