#!/usr/bin/env python3
"""CPU instance color/texture/boundary diagnostics; no learned model imports.

Definitions are frozen in --config. Output JSONL preserves arrays/events;
the accompanying CSV flattens RGB arrays and stores event lists as JSON cells.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def digest_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rgb(path, size):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize(tuple(size), Image.Resampling.BILINEAR),
                          dtype=np.float32) / 255.0


def visible_mask(path, size, threshold):
    if path is None:
        return np.zeros((size[1], size[0]), dtype=bool), 0
    with Image.open(path) as image:
        alpha = np.asarray(image)
    if alpha.ndim != 2:
        raise ValueError(f"Expected scalar alpha mask: {path}")
    binary = alpha.astype(np.float32) / 255.0 > threshold
    count_original = int(binary.sum())
    resized = np.asarray(Image.fromarray(binary.astype(np.float32)).resize(tuple(size), Image.Resampling.BOX)) > 0
    return resized, count_original


def sobel_magnitude(rgb, gray_weights):
    gray = np.sum(rgb * np.asarray(gray_weights, dtype=np.float32)[None, None, :], axis=-1)
    p = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]) / 8.0
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def boundary_band(mask, radius):
    if radius < 1:
        raise ValueError("Boundary radius must be positive")
    padded = np.pad(mask.astype(np.uint8) * 255, radius, mode="constant")
    image = Image.fromarray(padded)
    dilated = np.asarray(image.filter(ImageFilter.MaxFilter(2 * radius + 1))) > 0
    eroded = np.asarray(image.filter(ImageFilter.MinFilter(2 * radius + 1))) > 0
    return (dilated & ~eroded)[radius:-radius, radius:-radius]


def scalar_mean(values, mask):
    return float(values[mask].mean(dtype=np.float64)) if mask.any() else None


def image_features(rgb, gradient, common, boundary, threshold):
    if not common.any():
        return {"mean_rgb": None, "texture_sobel_mean": None,
                "boundary_sobel_mean": None, "boundary_edge_fraction": None}
    return {"mean_rgb": rgb[common].mean(axis=0, dtype=np.float64).tolist(),
            "texture_sobel_mean": scalar_mean(gradient, common),
            "boundary_sobel_mean": scalar_mean(gradient, boundary),
            "boundary_edge_fraction": scalar_mean((gradient > threshold).astype(np.float32), boundary)}


def compare_features(current, reference, current_gradient, reference_gradient, boundary):
    if current["mean_rgb"] is None or reference["mean_rgb"] is None:
        return {"mean_rgb_delta": None, "mean_rgb_delta_l1": None,
                "texture_sobel_delta": None, "boundary_sobel_delta": None,
                "boundary_edge_fraction_delta": None, "boundary_gradient_mae": None}
    difference = np.asarray(current["mean_rgb"]) - np.asarray(reference["mean_rgb"])
    return {"mean_rgb_delta": difference.tolist(), "mean_rgb_delta_l1": float(np.abs(difference).mean()),
            "texture_sobel_delta": current["texture_sobel_mean"] - reference["texture_sobel_mean"],
            "boundary_sobel_delta": current["boundary_sobel_mean"] - reference["boundary_sobel_mean"],
            "boundary_edge_fraction_delta": current["boundary_edge_fraction"] - reference["boundary_edge_fraction"],
            "boundary_gradient_mae": scalar_mean(np.abs(current_gradient - reference_gradient), boundary)}


def flatten(row):
    flat = {}
    for key, value in row.items():
        if key in ("features", "comparisons", "temporal_delta"):
            for group, fields in value.items():
                for field, measurement in fields.items():
                    prefix = f"{key}.{group}.{field}"
                    if "rgb" in field and isinstance(measurement, list):
                        for channel, number in zip("rgb", measurement):
                            flat[f"{prefix}.{channel}"] = number
                    elif "rgb" in field and field != "mean_rgb_delta_l1" and measurement is None:
                        for channel in "rgb":
                            flat[f"{prefix}.{channel}"] = None
                    else:
                        flat[prefix] = measurement
        elif isinstance(value, (list, dict)):
            flat[key] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        else:
            flat[key] = value
    return flat


def load_manifest(path, data_root, config):
    groups = defaultdict(list)
    universe = defaultdict(set)
    exposures = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row["edit_mode"] not in config["edit_modes"] or row["reconstruction_step"] not in config["stages"]:
            continue
        row["paths"] = {**row["paths"], "masks": dict(row["paths"].get("masks", {}))}
        for role in ("input", "gt"):
            row["paths"][role] = str((data_root / row["paths"][role]).resolve())
        for name, filename in row["paths"]["masks"].items():
            row["paths"]["masks"][name] = str((data_root / filename).resolve())
        sequence = row["sequence_id"]
        universe[sequence].update(row.get("active_instance_tokens", []))
        key = (sequence, row["frame_index"], row["reconstruction_step"], row["edit_mode"])
        if key in exposures:
            raise ValueError(f"Duplicate manifest identity: {key}")
        exposures[key] = row
        groups[(sequence, row["frame_index"], row["edit_mode"])].append(row)
    return groups, universe, exposures


def verify_file(path, expected, checked):
    if path not in checked:
        checked[path] = digest_file(path)
    if expected and checked[path] != expected:
        raise ValueError(f"SHA mismatch: {path}")
    return checked[path]


def analyze(args):
    config = json.loads(args.config.read_text())
    config_sha = digest_file(args.config)
    if config_sha != args.config_sha256:
        raise ValueError("Instance analysis config differs from preregistered SHA")
    data_root = (args.data_root or args.manifest.parent).resolve()
    groups, universe, exposures = load_manifest(args.manifest, data_root, config)
    selected_groups = {key: rows for key, rows in groups.items()
                       if (not args.sequence or key[0] in args.sequence)
                       and (not args.split or rows[0]["research_split"] in args.split)}
    if not selected_groups:
        raise ValueError("No selected instance sequences")
    expected_keys = {(row["sequence_id"], row["frame_index"], row["reconstruction_step"], row["edit_mode"], branch)
                     for rows in selected_groups.values() for row in rows for branch in config["branches"]}
    predictions = {}
    for journal in sorted(args.predictions_root.rglob("predictions.jsonl")):
        for line in journal.read_text().splitlines():
            prediction = json.loads(line)
            key = tuple(prediction[field] for field in ("sequence_id", "frame_index", "reconstruction_step", "edit_mode", "branch"))
            if key not in expected_keys:
                continue
            if key in predictions:
                raise ValueError(f"Duplicate prediction identity: {key}")
            predictions[key] = prediction
    missing = expected_keys - set(predictions)
    if missing and not args.allow_partial:
        raise ValueError(f"Missing {len(missing)} required predictions; use explicit --allow-partial for interim results")
    args.output_root.mkdir(parents=True, exist_ok=True)
    for filename in ("instances.jsonl", "instances.csv", "summary.json"):
        if (args.output_root / filename).exists():
            raise FileExistsError(args.output_root / filename)
    first_times = {}
    events_by_instance = defaultdict(list)
    for rows in selected_groups.values():
        for row in rows:
            first_times[row["sequence_id"]] = min(first_times.get(row["sequence_id"], row["timestamp_us"]), row["timestamp_us"])
            for event in row.get("events", []):
                if event.get("instance_token"):
                    events_by_instance[(row["sequence_id"], row["reconstruction_step"], event["instance_token"])].append(
                        {"frame_index": row["frame_index"], "timestamp_us": row["timestamp_us"], **event})
    checked = {}
    previous = {}
    counts = defaultdict(int)
    object_summary = defaultdict(lambda: {"records": 0, "visible_records": 0, "zero_visible_records": 0, "event_records": 0})
    protocols = set()
    csv_writer = None
    with (args.output_root / "instances.jsonl.tmp").open("w") as jsonl, (args.output_root / "instances.csv.tmp").open("w", newline="") as csv_handle:
        for group_key, rows in sorted(selected_groups.items()):
            sequence, frame_index, edit_mode = group_key
            if {r["reconstruction_step"] for r in rows} != set(config["stages"]):
                raise ValueError(f"Common region requires both frozen stages: {group_key}")
            if len({(r["sample_data_token"], r["timestamp_us"], r["paths"]["gt"]) for r in rows}) > 1:
                # GT may be stored twice. Equal exposure identity and byte SHA
                # are sufficient; distinct paths alone are not a mismatch.
                if len({(r["sample_data_token"], r["timestamp_us"], r["file_sha256"]["gt"]) for r in rows}) != 1:
                    raise ValueError(f"Exposure/GT mismatch across stages: {group_key}")
            image_cache = {}
            gradient_cache = {}
            masks = {}
            for row in rows:
                stage = row["reconstruction_step"]
                for token in sorted(universe[sequence]):
                    role = f"instance_{token}_alpha"
                    path = row["paths"]["masks"].get(role)
                    if path:
                        verify_file(path, row.get("file_sha256", {}).get("masks", {}).get(role), checked)
                    elif token in row.get("active_instance_tokens", []):
                        raise ValueError(f"Active instance mask missing: {sequence}/{frame_index}/{stage}/{token}")
                    masks[(stage, token)] = visible_mask(path, config["image_size"], config["source_visibility_threshold"])
            for token in sorted(universe[sequence]):
                common = np.logical_or.reduce([masks[(r["reconstruction_step"], token)][0] for r in rows])
                boundary = boundary_band(common, config["boundary_radius_pixels"])
                for row in sorted(rows, key=lambda r: r["reconstruction_step"]):
                    stage = row["reconstruction_step"]
                    condition_mask, native_count = masks[(stage, token)]
                    condition_visible = bool(condition_mask.any())
                    measure_mask = common if condition_visible else np.zeros_like(common)
                    measure_boundary = boundary if condition_visible else np.zeros_like(boundary)
                    object_visibility = next((v for v in row.get("object_visibility", []) if v["instance_token"] == token), None)
                    current_events = [event for event in row.get("events", []) if event.get("instance_token") == token]
                    near_events = [event for event in events_by_instance[(sequence, stage, token)]
                                   if abs(event["frame_index"] - frame_index) <= config["event_neighborhood_frames"]]
                    for branch in config["branches"]:
                        prediction_key = (sequence, frame_index, stage, edit_mode, branch)
                        if prediction_key not in predictions:
                            continue
                        prediction = predictions[prediction_key]
                        protocols.add(prediction["protocol_sha256"])
                        paths = {"input": row["paths"]["input"], "gt": row["paths"]["gt"], "output": prediction["output_path"]}
                        for role, path in paths.items():
                            expected = prediction["output_sha256"] if role == "output" else row.get("file_sha256", {}).get(role)
                            verify_file(path, expected, checked)
                            if path not in image_cache:
                                image_cache[path] = read_rgb(path, config["image_size"])
                                gradient_cache[path] = sobel_magnitude(image_cache[path], config["grayscale_weights"])
                        features = {role: image_features(image_cache[path], gradient_cache[path], measure_mask,
                                    measure_boundary, config["edge_threshold"]) for role, path in paths.items()}
                        comparisons = {f"output_minus_{role}": compare_features(features["output"], features[role],
                            gradient_cache[paths["output"]], gradient_cache[paths[role]], measure_boundary) for role in ("gt", "input")}
                        comparisons["input_minus_gt"] = compare_features(features["input"], features["gt"],
                            gradient_cache[paths["input"]], gradient_cache[paths["gt"]], measure_boundary)
                        temporal = {}
                        prior_key = (sequence, stage, edit_mode, token, branch)
                        prior = previous.get(prior_key)
                        adjacent = prior is not None and prior["frame_index"] == frame_index - 1
                        for role in ("input", "gt", "output"):
                            before = prior["features"][role] if adjacent else None
                            now = features[role]
                            valid = before is not None and before["mean_rgb"] is not None and now["mean_rgb"] is not None
                            temporal[role] = {"mean_rgb_delta": (np.asarray(now["mean_rgb"]) - np.asarray(before["mean_rgb"])).tolist() if valid else None,
                                "texture_sobel_delta": now["texture_sobel_mean"] - before["texture_sobel_mean"] if valid else None,
                                "boundary_sobel_delta": now["boundary_sobel_mean"] - before["boundary_sobel_mean"] if valid else None}
                        previous[prior_key] = {"frame_index": frame_index, "features": features}
                        result = {field: row[field] for field in ("sequence_id", "frame_index", "scene", "log_token", "camera",
                                  "sample_data_token", "timestamp_us", "research_split", "reconstruction_step", "edit_mode")}
                        result.update({"branch": branch, "instance_token": token,
                            "status": "measured" if condition_visible else "N/A_zero_condition_visibility",
                            "relative_time_s": (row["timestamp_us"] - first_times[sequence]) / 1e6,
                            "active_in_condition": token in row.get("active_instance_tokens", []),
                            "native_visible_pixels_from_saved_alpha": native_count,
                            "condition_visible_pixels_eval": int(condition_mask.sum()),
                            "common_visible_pixels_eval": int(common.sum()), "common_boundary_pixels_eval": int(boundary.sum()),
                            "source_object_visibility": object_visibility, "events": current_events, "nearby_events": near_events,
                            "previous_frame_index": prior["frame_index"] if adjacent else None,
                            "delta_time_s": (row["timestamp_us"] - prior["timestamp_us"]) / 1e6 if adjacent else None,
                            "features": features, "comparisons": comparisons, "temporal_delta": temporal,
                            "analysis_config_sha256": config_sha, "inference_protocol_sha256": prediction["protocol_sha256"],
                            "output_sha256": prediction["output_sha256"]})
                        previous[prior_key]["timestamp_us"] = row["timestamp_us"]
                        jsonl.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                        flat = flatten(result)
                        if csv_writer is None:
                            csv_writer = csv.DictWriter(csv_handle, fieldnames=list(flat))
                            csv_writer.writeheader()
                        csv_writer.writerow(flat)
                        counts[result["status"]] += 1
                        item = object_summary[(sequence, stage, token, branch)]
                        item["records"] += 1
                        item["visible_records"] += int(condition_visible)
                        item["zero_visible_records"] += int(not condition_visible)
                        item["event_records"] += int(bool(current_events))
            print(json.dumps({"sequence_id": sequence, "frame_index": frame_index, "records_written": sum(counts.values())}), flush=True)
    if len(protocols) > 1:
        raise ValueError("Mixed inference protocols in one instance analysis")
    (args.output_root / "instances.jsonl.tmp").replace(args.output_root / "instances.jsonl")
    (args.output_root / "instances.csv.tmp").replace(args.output_root / "instances.csv")
    summary = {"status": "partial" if missing else "complete", "analysis_id": config["analysis_id"],
        "config_sha256": config_sha, "manifest_sha256": digest_file(args.manifest),
        "script_sha256": digest_file(__file__), "predictions_expected": len(expected_keys),
        "predictions_available": len(predictions), "predictions_missing": len(missing),
        "missing_examples": sorted(missing)[:20], "records": dict(counts),
        "inference_protocol_sha256": sorted(protocols), "checked_files": len(checked),
        "numpy": np.__version__, "pillow": Image.__version__, "interpretation_limits": config["interpretation_limits"],
        "instances": [{"sequence_id": key[0], "reconstruction_step": key[1], "instance_token": key[2],
                       "branch": key[3], **value} for key, value in sorted(object_summary.items())]}
    save_json(args.output_root / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--predictions-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sequence", nargs="+")
    parser.add_argument("--split", nargs="+")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(analyze(args), ensure_ascii=False))


if __name__ == "__main__":
    main()
