"""Standard-library checks for the locked pilot and complete evaluation artifacts."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


METRICS = (
    "lpips", "psnr", "ssim", "asset_lpips", "asset_psnr", "asset_ssim",
    "input_lpips", "input_psnr", "input_ssim",
)
SPLITS = ("train", "val", "test")
METHODS = ("B1", "B2", "B3")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _bad_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=_bad_constant)


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum, f"Invalid integer {name}: {value!r}")
    return value


def _finite(value, name):
    _require(not isinstance(value, bool), f"Invalid numeric {name}: {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric {name}: {value!r}") from error
    _require(math.isfinite(number), f"Non-finite {name}: {value!r}")
    return number


def _same(actual, expected, name):
    if isinstance(actual, set) and isinstance(expected, set):
        _require(actual == expected,
                 f"{name} mismatch: missing={len(expected - actual)} "
                 f"{sorted(expected - actual)[:8]!r}, extra={len(actual - expected)} "
                 f"{sorted(actual - expected)[:8]!r}")
        return
    _require(actual == expected, f"{name} mismatch: expected {expected!r}, got {actual!r}")


def locked(root):
    """Verify immutable inputs against ready.json; return their current identities."""
    root = Path(root)
    ready = _read_json(root / "audit/ready.json")
    _require(ready.get("approved_for_pilot") is True, "Pilot is not approved in ready.json")
    config_path = root / "config.json"
    config_digest = sha(config_path)
    _same(config_digest, ready.get("config_sha256"), "Locked config SHA256")
    config = _read_json(config_path)
    initial_digest = sha(root / "checkpoints/init.pt")
    _same(initial_digest, ready.get("init_sha256"), "Locked initialization SHA256")
    manifests = {split: sha(root / "audit" / f"{split}.jsonl") for split in SPLITS}
    _same(manifests, ready.get("manifest_sha256"), "Locked manifest SHA256")
    return dict(config=config, config_sha256=config_digest, initial_sha256=initial_digest,
                manifest_sha256=manifests)


def validate_checkpoint(root, checkpoint, method):
    """Validate an already deserialized final checkpoint; this module never loads PT."""
    _require(method in METHODS, f"Unsupported checkpoint method: {method!r}")
    _require(isinstance(checkpoint, dict), "Checkpoint must be a deserialized dict")
    _require(isinstance(checkpoint.get("adapter"), dict) and bool(checkpoint["adapter"]),
             "Checkpoint adapter must be a nonempty dict")
    _require("optimizer" in checkpoint and isinstance(checkpoint["optimizer"], dict),
             "Checkpoint optimizer must be present as a dict")
    identity = locked(root)
    config = identity["config"]
    _same(checkpoint.get("method"), method, "Checkpoint method")
    step = _integer(checkpoint.get("step"), "checkpoint.step")
    _same(step, config["train_steps"], "Checkpoint final step")
    world = _integer(checkpoint.get("world_size"), "checkpoint.world_size", 1)
    _same(world, config["world_size"], "Checkpoint world size")
    _same(checkpoint.get("config_sha256"), identity["config_sha256"], "Checkpoint config SHA256")
    _same(checkpoint.get("train_sha256"), identity["manifest_sha256"]["train"], "Checkpoint train SHA256")
    return dict(method=method, step=step, world_size=world,
                config_sha256=identity["config_sha256"],
                train_sha256=identity["manifest_sha256"]["train"])


def _manifest(root, split):
    result = {}
    with (root / "audit" / f"{split}.jsonl").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line, parse_constant=_bad_constant)
            key = row["exposure_id"]
            _require(isinstance(key, str) and key and Path(key).name == key,
                     f"Invalid manifest ID on line {number}: {key!r}")
            _require(key not in result, f"Duplicate manifest ID: {key}")
            _require(type(row["edited"]) is bool, f"Invalid manifest edited flag: {key}")
            result[key] = row
    _require(bool(result), f"Empty {split} manifest")
    return result


def _bool_csv(value, name):
    _require(value in ("True", "False"), f"Invalid CSV boolean {name}: {value!r}")
    return value == "True"


def _int_csv(value, name, minimum=0):
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid CSV integer {name}: {value!r}") from error
    _require(result >= minimum, f"Invalid CSV integer {name}: {value!r}")
    return result


def _close(actual, expected, name):
    actual = _finite(actual, name)
    _require(math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10),
             f"{name} differs from per-image evidence: {actual} vs {expected}")


def _scene_means(rows, names):
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for name in names:
            if row[name] is not None:
                buckets[row["scene"]][name].append(row[name])
    return {name: math.fsum(means) / len(means)
            for name in names
            if (means := [math.fsum(values[name]) / len(values[name])
                          for values in buckets.values() if values[name]])}


def validate_evaluation(root, split, label):
    """Reject stale, partial, duplicate, non-finite or mismatched formal results.

    The caller must validate the deserialized final checkpoint separately before
    inference. Here its bytes are bound to the recorded checkpoint SHA256.
    """
    root = Path(root)
    _require(split in ("val", "test"), f"Unsupported evaluation split: {split!r}")
    _require(label in ("B0", *METHODS, "B3_mean"), f"Unsupported evaluation label: {label!r}")
    _require(label != "B3_mean" or split == "val", "Mean-gate intervention is validation-only")
    identity = locked(root)
    config = identity["config"]
    folder = root / "runs/evaluation" / split / label
    summary = _read_json(folder / "summary.json")
    _same(summary.get("method"), label, "Evaluation method")
    _same(summary.get("split"), split, "Evaluation split")
    _require(summary.get("engineering_only") is False, "Engineering results cannot be formal results")
    _same(summary.get("manifest_sha256"), identity["manifest_sha256"][split], "Evaluation manifest SHA256")
    _same(summary.get("config_sha256"), identity["config_sha256"], "Evaluation config SHA256")
    _same(summary.get("initial_sha256"), identity["initial_sha256"], "Evaluation initialization SHA256")
    _same(summary.get("precision"), "BF16", "Evaluation precision")
    _same(summary.get("resolution"), config["resolution"], "Evaluation resolution")
    _same(summary.get("history_frames"), config["history_frames"], "Evaluation history")
    _same(summary.get("batch"), 1, "Evaluation batch")
    _same(summary.get("diffusion_forward_calls"), config["diffusion_forward_calls"], "Evaluation DiT calls")
    method = "B3" if label == "B3_mean" else label
    if method == "B0":
        _require("checkpoint_step" in summary and "checkpoint_sha256" in summary,
                 "B0 checkpoint_step and checkpoint_sha256 must be explicit nulls")
        _same(summary["checkpoint_step"], None, "B0 checkpoint step")
        _same(summary["checkpoint_sha256"], None, "B0 adapter SHA256")
    else:
        _same(_integer(summary.get("checkpoint_step"), "summary.checkpoint_step"),
              config["train_steps"], "Evaluation final checkpoint step")
        _same(summary.get("checkpoint_sha256"), sha(root / "runs" / method / "final.pt"),
              "Evaluation checkpoint SHA256")

    manifest = _manifest(root, split)
    rows = {}
    with (folder / "per_image.csv").open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            key = record.get("id")
            _require(key not in rows, f"Duplicate evaluation ID: {key}")
            _require(key in manifest, f"Unexpected evaluation ID: {key}")
            expected = manifest[key]
            _same(record.get("scene"), expected["scene"], f"Scene for {key}")
            _same(record.get("camera"), expected["camera"], f"Camera for {key}")
            _same(_bool_csv(record.get("edited"), key), expected["edited"], f"Edited flag for {key}")
            _same(_int_csv(record.get("dit_calls"), f"{key}.dit_calls"),
                  config["diffusion_forward_calls"], f"DiT calls for {key}")
            seconds = _finite(record.get("seconds"), f"{key}.seconds")
            _require(seconds >= 0, f"Negative latency for {key}")
            _int_csv(record.get("peak_gpu_bytes"), f"{key}.peak_gpu_bytes")
            parsed = dict(id=key, scene=expected["scene"], edited=expected["edited"])
            for name in METRICS:
                if name.startswith("asset_") and expected["bbox"] is None:
                    _same(record.get(name), "", f"Absent ROI metric {key}.{name}")
                    parsed[name] = None
                else:
                    parsed[name] = _finite(record.get(name), f"{key}.{name}")
            rows[key] = parsed
    _same(set(rows), set(manifest), "Complete evaluation ID set")
    _same({path.stem for path in (folder / "images").glob("*.png") if path.is_file()},
          set(manifest), "Complete prediction PNG ID set")
    _same(_integer(summary.get("frames"), "summary.frames"), len(manifest), "Evaluation frame count")
    scenes = {row["scene"] for row in manifest.values()}
    _same(_integer(summary.get("scenes"), "summary.scenes"), len(scenes), "Evaluation scene count")
    expected_means = _scene_means(rows.values(), METRICS)
    for name, value in expected_means.items():
        _close(summary.get("scene_equal", {}).get(name), value, f"Scene-equal {name}")
    for state, flag in (("edited", True), ("unedited", False)):
        selected = [row for row in rows.values() if row["edited"] is flag]
        if selected:
            group = summary.get("by_edit_state", {}).get(state, {})
            _same(group.get("frames"), len(selected), f"{state} frame count")
            _same(group.get("scenes"), len({row["scene"] for row in selected}), f"{state} scene count")
            names = tuple(name for name in METRICS if not name.startswith("asset_"))
            for name, value in _scene_means(selected, names).items():
                _close(group.get("scene_equal", {}).get(name), value, f"{state} scene-equal {name}")
    for name in ("latency_median_seconds", "latency_p95_seconds", "peak_gpu_bytes"):
        _require(_finite(summary.get(name), name) >= 0, f"Negative summary {name}")
    return summary
