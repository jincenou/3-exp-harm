#!/usr/bin/env python3
"""Read committed long perturbation comparisons and summarize fixed image regions."""
import csv
import datetime
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
REGIONS = ("full", "perturb_box_fixed_image_coordinates", "outside_perturb_box")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths = sorted((ROOT / "runs/evaluation_long_v1").rglob("perturb_minus_clean.jsonl"))
    expected = {(scene, step, edit) for scene in ("scene-0018", "scene-0103", "scene-0637", "scene-1081")
                for step in (5000, 30000) for edit in ("multi", "none")}
    records, sources, seen = [], [], set()
    maximum_region_partition_residual = 0.0
    for path in paths:
        receipt_path = path.with_suffix(".receipt.json")
        if not receipt_path.exists():
            continue
        receipt = json.loads(receipt_path.read_text())
        data = [json.loads(line) for line in path.read_text().splitlines() if line]
        if receipt["sha256"] != sha(path) or receipt["rows"] != len(data):
            raise ValueError(f"Committed diagnostic checksum/count mismatch: {path}")
        keys = [[x["sequence_id"], x["reconstruction_step"], x["edit_mode"], x["frame_index"]] for x in data]
        if keys != receipt["keys"] or len(keys) != len({tuple(k) for k in keys}):
            raise ValueError(f"Committed diagnostic identities differ: {path}")
        first = data[0]
        condition = (first["scene"], first["reconstruction_step"], first["edit_mode"])
        if any((x["scene"], x["reconstruction_step"], x["edit_mode"], x["log_token"], x["research_split"]) !=
               (*condition, first["log_token"], first["research_split"]) for x in data):
            raise ValueError(f"Mixed condition or split within diagnostic: {path}")
        if condition in seen or condition not in expected:
            raise ValueError(f"Unexpected or duplicate condition: {condition}")
        seen.add(condition)
        if len(data) != 48 or [x["lag_from_fork"] for x in data] != list(range(48)):
            raise ValueError(f"Incomplete registered 48-frame followup: {path}")
        after = [x for x in data if x["lag_from_fork"] >= 4]
        if len(after) != 44 or any(x["original_perturbed_image_has_left_cache"] != (x["lag_from_fork"] >= 4) for x in data):
            raise ValueError(f"Cache departure labeling differs: {path}")
        for row in after:
            full, inside, outside = (row["difference_regions"][region] for region in REGIONS)
            if inside["pixels"] + outside["pixels"] != full["pixels"]:
                raise ValueError(f"Region pixels do not partition the image: {path}")
            for metric in ("output_mae", "gt_mae_increment"):
                reconstructed = (inside[metric]*inside["pixels"] + outside[metric]*outside["pixels"])/full["pixels"]
                residual = abs(reconstructed-full[metric])
                maximum_region_partition_residual = max(maximum_region_partition_residual, residual)
                if residual > 5e-8:
                    raise ValueError(f"Region means disagree with whole image: {path}")
        for region in REGIONS:
            records.append({"aggregation": "scene_condition", "research_split": first["research_split"],
                "scene": first["scene"], "log_token": first["log_token"],
                "reconstruction_step": first["reconstruction_step"], "edit_mode": first["edit_mode"],
                "region": region, "lag_min": 4, "lag_max": 47, "frames": len(after), "independent_logs": 1,
                "output_mae": mean(x["difference_regions"][region]["output_mae"] for x in after),
                "gt_mae_increment": mean(x["difference_regions"][region]["gt_mae_increment"] for x in after)})
        sources.append({"file": str(path), "sha256": sha(path), "receipt": str(receipt_path),
                        "receipt_sha256": sha(receipt_path), "rows": len(data), "post_cache_rows": len(after)})
    if seen != expected:
        raise ValueError(f"Waiting for committed conditions: {sorted(expected-seen)}")
    pooled = defaultdict(lambda: defaultdict(list))
    for row in records:
        key = tuple(row[k] for k in ("research_split", "reconstruction_step", "edit_mode", "region"))
        pooled[key][row["log_token"]].append(row)
    aggregate = []
    for key, logs in sorted(pooled.items()):
        values = {m: [sum(r[m]*r["frames"] for r in rows)/sum(r["frames"] for r in rows)
                      for rows in logs.values()] for m in ("output_mae", "gt_mae_increment")}
        aggregate.append({"aggregation": "split_log_equal", "research_split": key[0], "scene": "",
            "log_token": "", "reconstruction_step": key[1], "edit_mode": key[2], "region": key[3],
            "lag_min": 4, "lag_max": 47, "frames": sum(r["frames"] for rows in logs.values() for r in rows),
            "independent_logs": len(logs), **{m: mean(v) for m, v in values.items()}})
    destination = ROOT / "reports/perturb_regions_v1.csv"
    with destination.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records + aggregate)
    result = {"complete": True, "checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_comparison": "perturb_minus_clean", "source_conditions": len(seen), "source_frames": 16*48,
        "post_cache_frames": 16*44, "scene_region_rows": len(records), "split_region_rows": len(aggregate),
        "aggregation": "Frames averaged within scene x step x edit, frames pooled within log, then logs equally weighted; test and train separate.",
        "region_scope": "Fixed image-coordinate box and complement, not flow-tracked content or a validated static semantic region.",
        "metric_scale": "RGB [0,1] L1; output_mae is perturb-clean output difference; gt_mae_increment is MAE(perturb,GT)-MAE(clean,GT), positive means GT error increased.",
        "maximum_region_partition_residual": maximum_region_partition_residual,
        "output": str(destination), "output_sha256": sha(destination), "script_sha256": sha(Path(__file__)),
        "sources": sources}
    (ROOT / "audit/perturb_regions_v1_receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "sources"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
