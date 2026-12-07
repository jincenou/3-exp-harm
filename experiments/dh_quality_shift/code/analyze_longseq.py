#!/usr/bin/env python3
"""Report history=0 long-sequence checks using externally locked A/B policies.

Run only after the locked long-sequence queue has completed:
    python code/analyze_longseq.py

All modes and research splits remain separate. The evaluated candidate union is
descriptive; this program never selects a timestep on long-sequence data.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import analyze_shift as common

ROOT = Path(__file__).resolve().parents[1]
FULL_METRICS = ("lpips", "psnr", "ssim")
VERSIONS = {"30k", "5k"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lock_and_manifest(root):
    lock_path = root / "audit/longseq_selection.json"
    require(lock_path.is_file(), "Missing audit/longseq_selection.json; external policies must be locked first")
    lock = json.loads(lock_path.read_text())
    require(lock.get("status") == "locked" and lock.get("history") == 0, "Invalid longseq lock/history")
    require(set(lock.get("policy_by_mode", {})) == {"none", "multi"}, "Both modes need external policies")
    for mode, experiment in (("none", "A"), ("multi", "B")):
        source = root / f"audit/selection_{experiment}.json"
        require(source.is_file() and common.sha(source) == lock[f"source_{experiment}_sha256"], f"External {experiment} selection identity changed")
        selected = json.loads(source.read_text())
        require(lock["policy_by_mode"][mode] == selected, f"{mode} policy differs from external {experiment} lock")
        require(selected.get("selection_split") == "val", f"{experiment} selection must come from validation")
        require(all(type(selected[k]) is int and selected[k] > 0 for k in ("a", "b", "c")), f"Invalid {experiment} tau")
    grid = lock["taus"]
    require(len(grid) == len(set(grid)) and grid == sorted(grid), "Locked candidate list must be unique and sorted")
    required = {250} | {lock["policy_by_mode"][mode][name] for mode in ("none", "multi") for name in ("a", "b", "c")}
    require(required <= set(grid), "Lock lacks official or externally chosen candidates")
    require(all(type(t) is int and 0 < t < 1000 for t in grid), "Invalid locked tau")
    manifest_path = root / "manifests/longseq_all.jsonl"
    entries = common.read_manifest(manifest_path)
    require(bool(entries), "Empty longseq manifest")
    pairs = collections.defaultdict(dict)
    for row in entries:
        require(row["experiment"] == "longseq" and set(row["versions"]) == VERSIONS, "Invalid experiment/quality pair")
        require(row["split"] in ("train", "test"), "Longseq must preserve train/test; no selection validation split exists")
        mode = row["edit_mode"]
        require(mode in ("none", "multi"), "Unexpected edit mode")
        require(mode not in pairs[row["exposure_token"]], "Duplicate physical exposure/mode")
        pairs[row["exposure_token"]][mode] = row
    meta = {}
    for token, modes in pairs.items():
        require(set(modes) == {"none", "multi"}, f"Missing paired mode for {token}")
        a, b = modes["none"], modes["multi"]
        for field in ("scene", "log_token", "split", "camera", "timestamp_us", "sequence_id", "frame_index", "overlap_old_test_exposure"):
            require(a[field] == b[field], f"Same-exposure mode mismatch: {token}/{field}")
        gts = {v["gt_sha256"] for r in (a, b) for v in r["versions"].values()}
        require(len(gts) == 1, f"Four-condition GT mismatch for {token}")
        visibility = b["visible_by_version"]
        require(set(visibility) == VERSIONS and len(set(visibility.values())) == 1, f"One-sided longseq visibility requires separate analysis: {token}")
        visible = all(visibility.values())
        require(b["edited"] == visible and not a["edited"], f"Visibility flag mismatch: {token}")
        require(not any(a["visible_by_version"].values()), f"none mode contains visible assets: {token}")
        no_active = b["inserted_count"] == 0
        require(not (no_active and visible), f"Visible asset with zero active count: {token}")
        meta[token] = {k: a[k] for k in ("scene", "log_token", "split", "camera", "timestamp_us", "sequence_id", "frame_index", "overlap_old_test_exposure")}
        meta[token].update(visible_edit_exposure=visible, zero_visible_exposure=not visible,
                           no_active_object_exposure=no_active, active_but_invisible_exposure=(not no_active and not visible),
                           multi_inserted_count=b["inserted_count"])
    return lock, entries, meta, manifest_path


def read_complete(root, entries, grid, manifest_path):
    smoke_path = root / "audit/smoke.json"
    smoke = json.loads(smoke_path.read_text())
    require(smoke.get("status") == "passed", "Frozen runner smoke has not passed")
    identity = smoke["numerical_identity"]
    require(identity.get("history") == 0, "Unexpected feedback/history identity")
    # Check every source record before producing any report. load_records below
    # additionally checks source hashes, manifest identity and complete candidates.
    row_files = []
    for row in entries:
        stem = hashlib.sha256(row["key"].encode()).hexdigest()[:24]
        for version, source in row["versions"].items():
            path = root / "runs/longseq" / row["split"] / "rows" / f"{stem}_{version}.json"
            job = json.loads(path.read_text())
            require(job["identity"] == identity, f"Frozen numerical identity mismatch: {path}")
            require(job.get("edit_mode") == row["edit_mode"], f"Mode mismatch: {path}")
            for field in ("camera", "timestamp_us"):
                require(job[field] == row[field], f"{field} mismatch: {path}")
            for role in ("input", "gt"):
                require(job["source"][role] == source[role], f"{role} path mismatch: {path}")
            require(all(isinstance(job["input_metrics"][m], (int, float)) and math.isfinite(job["input_metrics"][m]) for m in FULL_METRICS), f"Invalid baseline metrics: {path}")
            row_files.append({"path": str(path), "sha256": common.sha(path)})
    predictions, baselines, receipt = common.load_records(entries, root / "runs/longseq", grid, common.sha(manifest_path))
    expected = len(entries) * 2
    require(len(baselines) == expected and len(predictions) == expected * len(grid), "Incomplete locked-candidate coverage")
    by_key = {r["key"]: r for r in entries}
    for item in predictions + baselines:
        item["edit_mode"] = by_key[item["key"]]["edit_mode"]
    return predictions, baselines, receipt, row_files


def cohort_names(split):
    names = ["all", "visible_edit_exposures", "zero_visible_exposures", "no_active_object_exposures", "active_but_invisible_exposures"]
    if split == "test":
        names += ["old_test_overlap", "old_test_nonoverlap", "visible_old_test_overlap", "visible_old_test_nonoverlap"]
    return names


def in_cohort(meta, name):
    if name == "all":
        return True
    if name == "visible_edit_exposures":
        return meta["visible_edit_exposure"]
    if name == "zero_visible_exposures":
        return meta["zero_visible_exposure"]
    if name == "no_active_object_exposures":
        return meta["no_active_object_exposure"]
    if name == "active_but_invisible_exposures":
        return meta["active_but_invisible_exposure"]
    overlap = meta["overlap_old_test_exposure"]
    if name == "old_test_overlap":
        return overlap
    if name == "old_test_nonoverlap":
        return not overlap
    if name == "visible_old_test_overlap":
        return overlap and meta["visible_edit_exposure"]
    if name == "visible_old_test_nonoverlap":
        return not overlap and meta["visible_edit_exposure"]
    raise ValueError(name)


def policy_report(curves, scenes, locked):
    values = {(r["version"], r["tau"]): r for r in curves}
    policies = []
    for version in ("30k", "5k"):
        roles = {"input": "input", "official250": 250, "a_from_external_production": locked["a"],
                 "b_from_external_5k": locked["b"], "c_external_joint": locked["c"],
                 "version_conditioned": locked["a"] if version == "30k" else locked["b"]}
        for role, tau in roles.items():
            policies.append(dict(version=version, policy=role, tau=tau,
                                 **{m: values[(version, tau)][m] for m in FULL_METRICS}))
    normalized = {"production": {r["tau"]: r["lpips"] for r in curves if r["version"] == "30k" and r["tau"] != "input"},
                  "5k": {r["tau"]: r["lpips"] for r in curves if r["version"] == "5k" and r["tau"] != "input"}}
    effects = common.policy_effects(normalized, locked)
    effects["E_30k"] = effects.pop("E_prod")
    effects["30k_gain_vs_joint"] = effects.pop("production_gain_vs_joint")
    effects["30k_gain_vs_250"] = effects.pop("production_gain_vs_250")
    normalized_scenes = [dict(r, version="production" if r["version"] == "30k" else r["version"]) for r in scenes if r["tau"] != "input"]
    per_scene = common.per_scene_effects(normalized_scenes, locked)
    for row in per_scene:
        row["E_30k"] = row.pop("E_prod")
        row["30k_gain_vs_joint"] = row.pop("production_gain_vs_joint")
        row["30k_gain_vs_250"] = row.pop("production_gain_vs_250")
    return {"external_a": locked["a"], "external_b": locked["b"], "external_c": locked["c"],
            "selected_on_longseq": False, "policy_scores": policies, "effects": effects, "per_scene_effects": per_scene}


def analyze(root):
    lock, entries, meta, manifest_path = lock_and_manifest(root)
    predictions, baselines, metrics_receipt, row_files = read_complete(root, entries, lock["taus"], manifest_path)
    all_rows = predictions + baselines
    exposure_csv, scene_csv, curve_csv = [], [], []
    cohort_reports = []
    # Split and mode are intentionally outside the common aggregation function:
    # neither can collapse into a single "physical exposure" or pooled policy.
    for split in ("train", "test"):
        for mode in ("none", "multi"):
            subset = [r for r in all_rows if r["split"] == split and r["edit_mode"] == mode]
            if not subset:
                continue
            exposures, _ = common.aggregate(subset)
            for r in exposures:
                m = meta[r["exposure_token"]]
                exposure_csv.append(dict(r, edit_mode=mode, **{k: m[k] for k in (
                    "camera", "timestamp_us", "sequence_id", "frame_index", "overlap_old_test_exposure",
                    "visible_edit_exposure", "zero_visible_exposure", "no_active_object_exposure", "active_but_invisible_exposure", "multi_inserted_count")}))
            for cohort in cohort_names(split):
                selected = [r for r in subset if in_cohort(meta[r["exposure_token"]], cohort)]
                tokens = {r["exposure_token"] for r in selected}
                if not selected:
                    cohort_reports.append(dict(split=split, edit_mode=mode, cohort=cohort, status="empty", n_exposures=0))
                    continue
                _, scenes = common.aggregate(selected)
                curves = common.global_rows(scenes)
                scene_csv.extend(dict(r, edit_mode=mode, cohort=cohort) for r in scenes)
                curve_csv.extend(dict(r, split=split, edit_mode=mode, cohort=cohort) for r in curves)
                report = policy_report(curves, scenes, lock["policy_by_mode"][mode])
                report.update(split=split, edit_mode=mode, cohort=cohort, status="complete", n_exposures=len(tokens),
                              n_scenes=len({r["scene"] for r in selected}), n_logs=len({r["log_token"] for r in selected}),
                              interpretation="descriptive within existing scenes; adjacent frames are not independent confirmations")
                cohort_reports.append(report)

    # The direct none/multi response comparison uses exactly the same visibly
    # edited exposure cohort, and only full-image scores (regional crops differ).
    comparisons = []
    for split in ("train", "test"):
        visible_curves = {(r["edit_mode"], r["version"], r["tau"]): r for r in curve_csv
                          if r["split"] == split and r["cohort"] == "visible_edit_exposures"}
        if not visible_curves:
            continue
        for version in ("30k", "5k"):
            for tau in ["input", *lock["taus"]]:
                a, b = visible_curves[("none", version, tau)], visible_curves[("multi", version, tau)]
                require(a["n_exposures"] == b["n_exposures"] and a["n_scenes"] == b["n_scenes"], "Unequal none/multi visible cohorts")
                comparisons.append(dict(split=split, version=version, tau=tau, n_exposures=a["n_exposures"],
                                        n_scenes=a["n_scenes"], n_logs=a["n_logs"],
                                        **{f"{m}_multi_minus_none": b[m] - a[m] for m in FULL_METRICS}))

    coverage = {}
    for split in ("train", "test", "all"):
        rows = [m for m in meta.values() if split == "all" or m["split"] == split]
        coverage[split] = {"physical_exposures": len(rows), "scenes": len({m["scene"] for m in rows}),
                           "logs": len({m["log_token"] for m in rows}),
                           "visible_edit_exposures": sum(m["visible_edit_exposure"] for m in rows),
                           "zero_visible_exposures": sum(m["zero_visible_exposure"] for m in rows),
                           "no_active_object_exposures": sum(m["no_active_object_exposure"] for m in rows),
                           "active_but_invisible_exposures": sum(m["active_but_invisible_exposure"] for m in rows),
                           "old_test_overlap_exposures": sum(m["overlap_old_test_exposure"] for m in rows)}
    output = root / "reports/longseq"
    output.mkdir(parents=True, exist_ok=True)
    common.save_csv(output / "curves.csv", curve_csv)
    common.save_csv(output / "per_scene.csv", scene_csv)
    common.save_csv(output / "per_exposure.csv", exposure_csv)
    summary = {
        "status": "complete", "manifest_sha256": common.sha(manifest_path),
        "longseq_selection_sha256": common.sha(root / "audit/longseq_selection.json"),
        "analysis_code_sha256": common.sha(__file__), "shared_analysis_code_sha256": common.sha(Path(common.__file__)),
        "metrics_receipt_sha256": metrics_receipt, "source_record_inventory_sha256": common.canonical_sha(row_files),
        "coverage": coverage, "manifest_mode_rows": len(entries), "complete_version_records": len(row_files),
        "prediction_count": len(predictions), "input_baseline_count": len(baselines),
        "history": 0, "locked_taus": lock["taus"], "external_policies": lock["policy_by_mode"],
        "version_label_mapping": {"30k": "production only for external policy formula", "5k": "5k"},
        "selected_on_longseq": False,
        "candidate_scope": "Only externally locked tau union evaluated; no seven-point or continuous optimum claim, and no longseq reselection.",
        "aggregation": "separate mode and train/test; exposure means within scene, then equal-weight scenes; none/multi are not independent exposures",
        "independence": "Three existing test scenes/logs and one training scene/log in the real dataset. Nonoverlapping test exposures remain in previously observed scenes, not new independent scenes. No frame-level significance or independent-sample confidence intervals.",
        "regional_metric_scope": "Regions are common across quality versions within a row; none/multi regional crops may differ, so direct mode-response comparison uses full-image metrics only.",
        "baseline_tau_label": "input", "cohorts": cohort_reports, "same_visible_exposure_mode_comparison": comparisons,
        "artifacts": {p.name: {"path": str(p), "sha256": common.sha(p)} for p in (output / "curves.csv", output / "per_scene.csv", output / "per_exposure.csv")},
    }
    common.write_json(output / "summary.json", summary)
    common.write_json(root / "audit/longseq_analysis_sources.json", {"status": "complete", "source_record_inventory_sha256": summary["source_record_inventory_sha256"], "records": row_files})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    summary = analyze(args.root.resolve())
    print(json.dumps({k: summary[k] for k in ("status", "coverage", "locked_taus", "prediction_count", "selected_on_longseq")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
