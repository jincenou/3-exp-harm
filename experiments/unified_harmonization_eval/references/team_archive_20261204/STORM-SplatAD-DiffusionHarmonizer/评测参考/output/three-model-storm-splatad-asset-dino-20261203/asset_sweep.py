"""Generate lossless outputs and score asset DINO-struct with whole-frame FID."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np

from shared import (FROZEN_CROPS, GRID, HERE, SHARDS, SOURCE, assert_source, blocks, digest, feature_file,
                    lines, load_selection, old_feature_file, write_json)

assert_source()
sys.path.insert(0, str(SOURCE))
from sweep_full import EVAL_SIZE, EXPECTED_METRIC, FID_CODE, FID_WEIGHTS, INPUT_SIZE, SEED, import_from, load_predictor, staged
from sweep import DINO_CODE, DINO_HUB, DINO_WEIGHTS
sys.path.pop(0)

SHORT_SIDE = 224
LONG_LIMIT = 640


def dino_metric(torch):
    from torchvision import transforms

    identity = {p.name: digest(p) for p in (DINO_CODE, DINO_WEIGHTS)}
    assert identity == {p.name: EXPECTED_METRIC[p] for p in (DINO_CODE, DINO_WEIGHTS)}
    official = import_from(DINO_CODE, "verified_asset_dino")
    displaced = {name: sys.modules.pop(name, None) for name in ("utils", "vision_transformer")}
    try:
        backbone = torch.hub.load(str(DINO_HUB), "dino_vitb8", source="local", pretrained=False)
    finally:
        for name, original in displaced.items():
            sys.modules.pop(name, None)
            if original is not None:
                sys.modules[name] = original
    backbone.load_state_dict(torch.load(DINO_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    backbone.to("cuda").eval().requires_grad_(False)
    transform = transforms.Compose([
        transforms.Resize(SHORT_SIDE, max_size=LONG_LIMIT), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    qkv = []

    def collect(_module, _inputs, output):
        qkv.append(output)

    hook = backbone.blocks[-1].attn.qkv.register_forward_hook(collect)

    def maps_for(batch):
        qkv.clear()
        backbone(batch)
        (tk,) = qkv
        batch_len, tokens, all_features = tk.shape
        assert all_features == 3 * 768
        keys = tk.reshape(batch_len, tokens, 3, 768)[:, :, 1].contiguous()
        norm = keys.norm(dim=2, keepdim=True)
        return (keys @ keys.transpose(1, 2)) / torch.clamp(norm @ norm.transpose(1, 2), min=1e-8)

    def distances(pictures, box, parity_check=False):
        items = torch.stack([transform(picture.crop(box)) for picture in pictures]).to("cuda")
        maps = maps_for(items)
        if parity_check:
            # Check vectorization against the released structure-map implementation.
            ex = official.VitExtractor.__new__(official.VitExtractor)
            ex.model, ex.model_name = backbone, "dino_vitb8"
            ex.hook_handlers, ex.layers_dict, ex.outputs_dict = [], {}, {}
            ex._init_hooks_data()
            for index in (0, 2):
                reference = ex.get_keys_self_sim_from_input(items[index:index + 1], layer_num=11)[0]
                torch.testing.assert_close(maps[index], reference, atol=2.5e-5, rtol=2.5e-5)
        qkv.clear()
        target_distance = (maps[1:] - maps[0]).square().mean(dim=(1, 2))
        input_distance = (maps[2:] - maps[1]).square().mean(dim=(1, 2))
        scores = torch.stack((input_distance, target_distance[1:]), dim=1)
        return scores.cpu().numpy(), float(target_distance[0].item())

    return distances, identity, hook


def fid_metric(torch):
    identity = {p.name: digest(p) for p in (FID_CODE, FID_WEIGHTS)}
    assert identity == {p.name: EXPECTED_METRIC[p] for p in (FID_CODE, FID_WEIGHTS)}
    model = import_from(FID_CODE, "verified_whole_fid").FIDPool3(
        torch.load(FID_WEIGHTS, map_location="cpu", weights_only=True)
    ).to("cuda").eval().requires_grad_(False)

    def capture(pictures):
        p = np.stack([np.asarray(image) for image in pictures])
        rgb = torch.from_numpy(p).to("cuda").permute(0, 3, 1, 2).float().div_(255)
        return model(rgb).float().cpu().numpy()

    return capture, identity


def save_frame(frame, model, row, t):
    p = HERE / "predictions" / model.lower() / row["dataset"] / f"t{t}" / f'{row["id"]}.png'
    p.parent.mkdir(parents=True, exist_ok=True)
    encoded = BytesIO()
    frame.save(encoded, format="PNG", compress_level=1)
    data = encoded.getvalue()
    temp = p.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(p)
    return sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(SHARDS))
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    assert 0 <= args.rank < SHARDS[args.model]
    boxes = {row["id"]: tuple(row["box"]) for row in lines(FROZEN_CROPS)}
    assert len(boxes) == 4229 and INPUT_SIZE == EVAL_SIZE == (512, 288)
    frozen = digest(FROZEN_CROPS)
    runner = digest(Path(__file__))
    pending = []
    for i, rows in enumerate(blocks(args.model, args.rank, load_selection())):
        path = feature_file(args.model, args.rank, i)
        receipt = path.with_suffix(".json")
        if receipt.exists():
            prior = json.loads(receipt.read_text())
            assert prior["ids"] == [row["id"] for row in rows] and prior["digest"] == digest(path)
            assert prior["crop_sha256"] == frozen and prior["runner_sha256"] == runner
        else:
            pending.append((i, rows))
    if not pending:
        print(f"COMPLETE {args.model}/{args.rank} verified existing", flush=True)
        return

    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print(f"LOADING {args.model}/{args.rank} {len(pending)} blocks", flush=True)
    predict, weights, predictor_hook = load_predictor(torch, args.model)
    capture, fid_id = fid_metric(torch)
    compare, dino_id, dino_hook = dino_metric(torch)
    print(f"READY {args.model}/{args.rank}", flush=True)
    parity = True

    try:
        with torch.inference_mode():
            for i, rows in pending:
                embeddings, differences, baselines, framesha = [], [], [], []
                start = time.monotonic()
                for j, row in enumerate(rows, 1):
                    source, camera = (staged(row, k) for k in ("input", "gt"))
                    predictions = predict(source)
                    assert len(predictions) == len(GRID) and all(p.size == INPUT_SIZE for p in predictions)
                    outputs = [camera, source, *predictions]
                    dino, baseline = compare(outputs, boxes[row["id"]], parity_check=parity)
                    parity = False
                    embeddings.append(capture(outputs))
                    differences.append(dino)
                    baselines.append(baseline)
                    framesha.append([save_frame(out, args.model, row, t) for t, out in zip(GRID, predictions, strict=True)])
                    if j == 1 or j % 16 == 0:
                        print(f"PROGRESS {args.model}/{args.rank} block={i} {j}/{len(rows)} elapsed={time.monotonic() - start:.1f}s", flush=True)
                ids = [row["id"] for row in rows]
                x, d, baseline = np.stack(embeddings), np.stack(differences), np.asarray(baselines)
                assert x.shape == (len(rows), 7, 2048) and d.shape == (len(rows), len(GRID), 2)
                assert np.isfinite(x).all() and np.isfinite(d).all() and np.isfinite(baseline).all()
                with np.load(old_feature_file(args.model, args.rank, i), allow_pickle=False) as previous:
                    assert list(previous["ids"]) == ids
                    old = previous["features"]
                    delta = float(np.max(np.abs(x - old)))
                    matched = bool(np.allclose(x, old, rtol=2e-5, atol=2e-5))
                path = feature_file(args.model, args.rank, i)
                temp = path.with_suffix(".part")
                with temp.open("wb") as handle:
                    np.savez_compressed(handle, ids=np.asarray(ids), features=x, dino=d,
                                        input_benchmark=baseline, frame_sha256=np.asarray(framesha))
                temp.replace(path)
                write_json(path.with_suffix(".json"), dict(
                    ids=ids, model=args.model, rank=args.rank, block=i, timesteps=GRID,
                    crop_sha256=frozen, runner_sha256=runner, digest=digest(path),
                    denoiser_calls=len(rows) * len(GRID), weights=weights,
                    metric_weights=fid_id | dino_id, inputs_wh=INPUT_SIZE, outputs_wh=INPUT_SIZE,
                    reference_asset_resolution=dict(short_side=SHORT_SIDE, longest_side_cap=LONG_LIMIT),
                    fid_matches_previous=matched, fid_max_absolute_difference=delta,
                    seed=SEED, elapsed_seconds=round(time.monotonic() - start, 2),
                ))
                print(f"BLOCK {args.model}/{args.rank} {i} {len(rows)} FID delta={delta:g}", flush=True)
    finally:
        predictor_hook.remove()
        dino_hook.remove()
    print(f"COMPLETE {args.model}/{args.rank}", flush=True)


if __name__ == "__main__":
    main()
