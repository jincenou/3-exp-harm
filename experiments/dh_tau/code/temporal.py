"""Local LANCZOS temporal ablation, with explicit independent/fixed histories.

B: each tau rolls its own saved predictions forward. A: all current calls use
B250's saved histories. First four frames have no history, as in the official
entry point. Unlike the official CLI, save round-to-nearest uint8 PNG at model
resolution and use LANCZOS throughout, matching this experiment's local B0.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from core import (ROOT, GRID, build, digest as core_digest, load_image, metrics,
                  roi_metrics, save_json, set_tau, sha, single_identity, validate_source)


OFFSETS = [-1, -2, -3, -4]
METRICS = ["lpips", "psnr", "ssim", "asset_lpips", "asset_psnr", "asset_ssim",
           "input_lpips", "input_psnr", "input_ssim"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def safe_component(value):
    value = str(value)
    if not value or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError(f"Unsafe path component: {value!r}")
    return value


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty result table")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def save_prediction(path, pred):
    rgb = ((pred[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
    rgb = rgb.permute(1, 2, 0).cpu().numpy()
    tmp = path.with_suffix(".tmp.png")
    Image.fromarray(rgb).save(tmp)
    tmp.replace(path)


def clone_image(source, destination):
    tmp = destination.with_suffix(".tmp.png")
    if tmp.exists():
        tmp.unlink()
    try:
        os.link(source, tmp)
    except OSError:
        shutil.copyfile(source, tmp)
    tmp.replace(destination)


def marker_identity():
    return {"core_sha256": sha(ROOT / "code/core.py"),
            "temporal_sha256": sha(Path(__file__)),
            "protocol_sha256": sha(ROOT / "audit/protocol.json")}


def reuse_verified(kind):
    path = ROOT / "audit/temporal_equivalence.json"
    if not path.exists():
        return False
    marker = read_json(path)
    return marker.get("identity") == marker_identity() and marker.get(kind, {}).get("passed") is True


def update_verification(kind, evidence):
    path = ROOT / "audit/temporal_equivalence.json"
    marker = read_json(path) if path.exists() else {}
    if marker.get("identity") != marker_identity():
        marker = {"identity": marker_identity()}
    marker[kind] = {"passed": True, "evidence": evidence}
    save_json(path, marker)


def sequence_dir(root, split, protocol, tau, version, sequence):
    return (root / split / protocol / f"tau_{tau}" / safe_component(sequence["scene"])
            / safe_component(sequence["camera"]) / safe_component(version)
            / safe_component(sequence["sequence_id"]))


def result_paths(directory, sample_id):
    sample_id = safe_component(sample_id)
    return directory / "rows" / f"{sample_id}.json", directory / "images" / f"{sample_id}.png"


def verified_record(directory, sample_id, expected_identity=None):
    record_path, image_path = result_paths(directory, sample_id)
    if not record_path.exists() or not image_path.exists():
        raise FileNotFoundError(f"Missing completed frame {sample_id} in {directory}")
    record = read_json(record_path)
    if expected_identity is not None and record.get("identity_sha256") != expected_identity:
        raise RuntimeError(f"Record identity mismatch: {record_path}")
    if record.get("id") != sample_id or sha(image_path) != record.get("image_sha256"):
        raise RuntimeError(f"Corrupt frame artifact: {record_path}")
    if record.get("dit_calls") != 1:
        raise RuntimeError(f"Not a single-DiT prediction: {record_path}")
    if not all(np.isfinite(record[k]) for k in ("lpips", "psnr", "ssim")):
        raise RuntimeError(f"Invalid metrics: {record_path}")
    return record, image_path


def verified_single(split, tau, sample_id):
    directory = ROOT / "runs/single" / split / f"tau_{tau}"
    identity = single_identity(split, tau)
    if read_json(directory / "identity.json") != identity:
        raise RuntimeError(f"Single-frame source identity mismatch: {directory}")
    record, image = verified_record(directory, sample_id, core_digest(identity))
    if record.get("protocol") != "single_history0" or record.get("tau") != tau:
        raise RuntimeError(f"Invalid no-history source: {directory}")
    return record, image


def compare_predictions(record, image_path, reference, reference_image):
    same_image = sha(image_path) == sha(reference_image)
    differences = {k: abs(record[k] - reference[k]) for k in METRICS
                   if record.get(k) is not None and reference.get(k) is not None}
    if not same_image or any(v != 0 for v in differences.values()):
        raise RuntimeError(f"Temporal equivalence failed for {record['id']}: "
                           f"same_image={same_image}, metric_differences={differences}")
    return {"id": record["id"], "image_sha256": sha(image_path),
            "reference_image": str(reference_image), "metric_abs_differences": differences}


def aggregate(rows):
    result = {}
    per_scene = []
    for label, part in (("all", rows), ("first_four", [r for r in rows if r["frame_index"] < 4]),
                        ("fifth_and_later", [r for r in rows if r["frame_index"] >= 4])):
        frame_references = len(part)
        unique_exposures = len({r["id"] for r in part})
        if label == "first_four":
            unique = {}
            for row in part:
                if row["id"] in unique:
                    previous = unique[row["id"]]
                    if any(previous.get(key) != row.get(key) for key in METRICS):
                        raise RuntimeError("Repeated no-history exposure has inconsistent metrics")
                unique[row["id"]] = row
            part = list(unique.values())
        scene_rows = []
        for scene in sorted({r["scene"] for r in part}):
            subset = [r for r in part if r["scene"] == scene]
            entry = {"stage": label, "scene": scene, "count": len(subset),
                     "sequences": len({r["sequence_id"] for r in subset})}
            for key in METRICS:
                values = [r[key] for r in subset if r.get(key) is not None]
                entry[key] = float(np.mean(values)) if values else None
            scene_rows.append(entry)
        result[label] = {"frames": len(part), "frame_references": frame_references,
                         "unique_exposures": unique_exposures,
                         "weighting": "unique exposure then scene equal" if label == "first_four"
                                      else "sequence frame reference then scene equal",
                         "scenes": len(scene_rows),
                         "scene_equal": {key: float(np.mean([r[key] for r in scene_rows if r[key] is not None]))
                                         if any(r[key] is not None for r in scene_rows) else None
                                         for key in METRICS}}
        per_scene.extend(scene_rows)
    return result, per_scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--tau", required=True, type=int)
    parser.add_argument("--protocol", required=True, choices=["A", "B"])
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit-sequences", type=int)
    parser.add_argument("--limit-frames", type=int)
    args = parser.parse_args()
    if args.tau not in GRID or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("A tau in the locked grid and valid shard indices are required")
    if args.limit_frames is not None and args.limit_frames < 5:
        raise ValueError("Temporal smoke must include at least five frames")
    torch.set_num_threads(4)
    manifest_path = ROOT / "audit" / f"{args.split}.jsonl"
    manifest = {r["exposure_id"]: r for r in map(json.loads, manifest_path.read_text().splitlines())}
    sequence_path = ROOT / "audit/sequences.json"
    sequence_manifest = read_json(sequence_path)
    version = sequence_manifest["dataset_version"]
    sequences = sequence_manifest["splits"][args.split]
    if args.limit_sequences:
        sequences = sequences[:args.limit_sequences]
    sequences = sequences[args.shard_index::args.shard_count]
    if not sequences:
        raise ValueError("Empty temporal shard")
    engineering = args.limit_sequences is not None or args.limit_frames is not None
    if not engineering:
        if read_json(ROOT / "audit/smoke.json")["status"] != "passed":
            raise RuntimeError("Single-frame engineering validation has not passed")
        if args.split == "test":
            if not read_json(ROOT / "audit/selection.json"):
                raise RuntimeError("Test requires locked single-frame validation selection")
            temporal_selection = read_json(ROOT / "audit/temporal_selection.json")
            if temporal_selection.get("status") != "locked" or temporal_selection.get("grid") != GRID:
                raise RuntimeError("Test requires locked temporal validation selection on this grid")
    output_root = ROOT / "runs" / ("temporal_smoke" if engineering else "temporal")
    shared_identity = {"manifest_sha256": sha(manifest_path), "sequences_sha256": sha(sequence_path),
                       **marker_identity(), "dataset_version": version,
                       "preprocessing": "RGB PIL LANCZOS 1024x576; float32 /127.5-1; BF16 autocast",
                       "history": "previous rounded uint8 model-resolution PNG reread with LANCZOS",
                       "history_offsets": OFFSETS, "precision": "BF16", "batch": 1, "seed": 42,
                       "engineering_only": engineering,
                       "official_cli_difference": "LANCZOS instead of BILINEAR; round PNG at 1024x576 instead of truncation and native-size resize"}
    model = None
    perceptual = None
    calls = [0]
    all_rows = []
    a250_evidence = []
    single_evidence = []

    def initialize_model():
        nonlocal model, perceptual
        if model is None:
            import lpips
            model = build(args.tau)
            set_tau(model, args.tau)
            if any(p.requires_grad for p in model.parameters()):
                raise RuntimeError("Temporal model must be fully frozen")
            model.unet.dit.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
            perceptual = lpips.LPIPS(net="vgg").cuda().eval().requires_grad_(False)

    for sequence in sequences:
        ids = sequence["frames"][:args.limit_frames] if args.limit_frames else sequence["frames"]
        rows = [manifest[sample_id] for sample_id in ids]
        timestamps = [r["timestamp_us"] for r in rows]
        if timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps):
            raise ValueError(f"Unordered or duplicate timestamps: {sequence['sequence_id']}")
        if any(r["scene"] != sequence["scene"] or r["camera"] != sequence["camera"] for r in rows):
            raise ValueError("Sequence crosses scenes/cameras")
        out = sequence_dir(output_root, args.split, args.protocol, args.tau, version, sequence)
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "rows").mkdir(exist_ok=True)
        baseline = sequence_dir(output_root, args.split, "B", 250, version, sequence)
        identity = {**shared_identity, "protocol": args.protocol, "tau": args.tau,
                    "history_tau": 250 if args.protocol == "A" else args.tau,
                    "sequence": sequence, "frames": ids}
        identity_hash = digest(identity)
        identity_path = out / "identity.json"
        if identity_path.exists() and read_json(identity_path) != identity:
            raise RuntimeError(f"Existing temporal identity mismatch: {out}")
        save_json(identity_path, identity)
        if args.protocol == "A":
            if not (baseline / "complete.json").exists():
                raise RuntimeError(f"Protocol A needs completed B250 history: {baseline}")
            baseline_identity = read_json(baseline / "identity.json")
            for key, value in shared_identity.items():
                if baseline_identity.get(key) != value:
                    raise RuntimeError(f"B250 history identity mismatch in {key}: {baseline}")
            if baseline_identity["frames"] != ids:
                raise RuntimeError("B250 history frame coverage differs")
        sequence_rows = []
        for index, metadata in enumerate(rows):
            sample_id = metadata["exposure_id"]
            record_path, image_path = result_paths(out, sample_id)
            history_dir = baseline if args.protocol == "A" else out
            history = []
            if index >= 4:
                for offset in OFFSETS:
                    previous_id = ids[index + offset]
                    history_identity = digest(baseline_identity) if args.protocol == "A" else identity_hash
                    previous, previous_image = verified_record(history_dir, previous_id, history_identity)
                    if previous["frame_index"] != index + offset:
                        raise RuntimeError("History index mismatch")
                    history.append({"id": previous_id, "path": str(previous_image),
                                    "image_sha256": previous["image_sha256"],
                                    "timestamp_us": rows[index + offset]["timestamp_us"]})
            if record_path.exists():
                record, _ = verified_record(out, sample_id, identity_hash)
                if record.get("history") != history:
                    raise RuntimeError(f"History changed since frame completion: {record_path}")
            else:
                reuse_dir = None
                if not engineering and args.protocol == "A" and args.tau == 250 and reuse_verified("A250_equals_B250"):
                    reuse_dir = baseline
                elif not engineering and index < 4 and reuse_verified("no_history_equals_single"):
                    candidate = ROOT / "runs/single" / args.split / f"tau_{args.tau}"
                    if (candidate / "rows" / f"{sample_id}.json").exists():
                        reuse_dir = candidate
                if reuse_dir is not None:
                    if reuse_dir == baseline:
                        original, original_image = verified_record(reuse_dir, sample_id, digest(baseline_identity))
                    else:
                        original, original_image = verified_single(args.split, args.tau, sample_id)
                    if original.get("tau") != args.tau:
                        raise RuntimeError("Reuse source has wrong tau")
                    clone_image(original_image, image_path)
                    measured = {key: original.get(key) for key in METRICS}
                    measured.update(roi=original.get("roi"), seconds=original.get("seconds"),
                                    peak_gpu_bytes=original.get("peak_gpu_bytes"), dit_calls=1)
                    reused = {"record": str(reuse_dir / "rows" / f"{sample_id}.json"),
                              "image_sha256": original["image_sha256"],
                              "source_identity_sha256": original["identity_sha256"],
                              "verification": str(ROOT / "audit/temporal_equivalence.json")}
                else:
                    validate_source(metadata)
                    initialize_model()
                    source = load_image(metadata["paths"]["input"])
                    stack = [source] + [load_image(h["path"]) for h in history]
                    x = torch.stack(stack, dim=1)[None].cuda().to(torch.bfloat16)
                    gt = load_image(metadata["paths"]["gt"])[None].cuda()
                    torch.cuda.reset_peak_memory_stats()
                    calls[0] = 0
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        output = model(x)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    peak = torch.cuda.max_memory_allocated()
                    if calls[0] != 1 or not torch.isfinite(output).all():
                        raise RuntimeError("Invalid temporal prediction or DiT call count")
                    pred = output[:, :, 0].float()
                    with torch.inference_mode():
                        measured = metrics(pred, gt, perceptual)
                        measured.update(roi_metrics(pred, gt, perceptual, metadata.get("bbox")))
                        measured.update({"input_" + k: v for k, v in metrics(source[None].cuda(), gt, perceptual).items()})
                    measured.update(seconds=elapsed, peak_gpu_bytes=peak, dit_calls=calls[0])
                    save_prediction(image_path, pred)
                    reused = None
                    del x, gt, output, pred
                record = {"id": sample_id, "scene": metadata["scene"], "camera": metadata["camera"],
                          "sequence_id": sequence["sequence_id"], "version": version,
                          "timestamp_us": metadata["timestamp_us"], "frame_index": index,
                          "history_frames": len(history), "history": history,
                          "protocol": args.protocol, "tau": args.tau,
                          "edited": metadata.get("edited"), "identity_sha256": identity_hash,
                          "image_sha256": sha(image_path), "inference_reused": reused, **measured}
                save_json(record_path, record)
            if engineering and args.protocol == "A" and args.tau == 250:
                reference, reference_image = verified_record(baseline, sample_id, digest(baseline_identity))
                a250_evidence.append(compare_predictions(record, image_path, reference, reference_image))
            if engineering and index < 4:
                single = ROOT / "runs/single" / args.split / f"tau_{args.tau}"
                if (single / "rows" / f"{sample_id}.json").exists():
                    reference, reference_image = verified_single(args.split, args.tau, sample_id)
                    single_evidence.append(compare_predictions(record, image_path, reference, reference_image))
            sequence_rows.append(record)
            print(json.dumps({"protocol": args.protocol, "tau": args.tau, "split": args.split,
                              "sequence": sequence["sequence_id"], "done": index + 1,
                              "total": len(ids), "reused": record["inference_reused"] is not None}), flush=True)
        summary, per_scene = aggregate(sequence_rows)
        save_json(out / "summary.json", summary)
        write_csv(out / "per_image.csv", sequence_rows)
        save_json(out / "complete.json", {"identity_sha256": identity_hash, "frames": len(sequence_rows),
                                          "history_frames_evaluated": sum(r["frame_index"] >= 4 for r in sequence_rows),
                                          "records_sha256": digest(sequence_rows)})
        all_rows.extend(sequence_rows)
    if a250_evidence and any(r["history_frames"] == 4 for r in all_rows):
        update_verification("A250_equals_B250", a250_evidence)
    if single_evidence:
        update_verification("no_history_equals_single", single_evidence)
    summary, per_scene = aggregate(all_rows)
    shard_out = output_root / args.split / args.protocol / f"tau_{args.tau}" / "shards"
    shard_out.mkdir(parents=True, exist_ok=True)
    prefix = f"shard_{args.shard_index}_of_{args.shard_count}"
    write_csv(shard_out / f"{prefix}_per_image.csv", all_rows)
    write_csv(shard_out / f"{prefix}_per_scene.csv", per_scene)
    save_json(shard_out / f"{prefix}_summary.json", {"protocol": args.protocol, "tau": args.tau,
                                                   "engineering_only": engineering, "coverage": summary,
                                                   "sequences": len(sequences), "frames": len(all_rows)})


if __name__ == "__main__":
    main()
