#!/usr/bin/env python3
"""Prepare/reuse/report zero-visible-edit controls without changing frozen scans.

Commands, from the experiment root:
  python code/zero_edit_supplement.py prepare
  python code/zero_edit_supplement.py reuse
  python code/zero_edit_supplement.py summarize

prepare needs only frozen manifests. reuse requires the complete seven-point A
scan, checks actual matching A/B input and GT bytes, and writes a separate
B_zero_reused tree. summarize additionally requires real B inference for the
nonidentical-zero and one-sided rows. Only full-image metrics are reused.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = (50, 100, 175, 250, 350, 500, 750)
VERSIONS = ("production", "5k")
METRICS = ("lpips", "psnr", "ssim")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_rows(path):
    data = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    assert len({r["key"] for r in data}) == len(data), f"Duplicate keys: {path}"
    return data


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def write_jsonl(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for r in data)
    if path.exists():
        assert read_rows(path) == data, f"Refusing to change existing prepared manifest: {path}"
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def record_path(root, row, version, experiment=None):
    token = hashlib.sha256(row["key"].encode()).hexdigest()[:24]
    return root / "runs" / (experiment or row["experiment"]) / row["split"] / "rows" / f"{token}_{version}.json"


def counts(rows):
    return {"rows": len(rows), "unique_exposures": len({r["exposure_token"] for r in rows}),
            "scenes": len({r["scene"] for r in rows}), "logs": len({r["log_token"] for r in rows}),
            "rows_by_split": dict(sorted(collections.Counter(r["split"] for r in rows).items()))}


def classify(a_rows, zero, one_sided):
    amap = {r["key"]: r for r in a_rows}
    assert len(amap) == len(a_rows)
    assert not ({r["key"] for r in zero} & {r["key"] for r in one_sided})
    reusable, different = [], []
    comparisons = []
    for b in zero + one_sided:
        a = amap[b["a_key"]]
        assert b["experiment"] == "B" and a["experiment"] == "A"
        assert set(a["versions"]) == set(b["versions"]) == set(VERSIONS)
        for field in ("exposure_token", "camera", "timestamp_us", "scene", "log_token", "split"):
            assert a[field] == b[field], (b["key"], field)
        for version in VERSIONS:
            assert a["versions"][version]["gt_sha256"] == b["versions"][version]["gt_sha256"], (b["key"], version, "GT mismatch")
    for b in zero:
        assert b["visibility_class"] == "both_zero" and not b["edited"], b["key"]
        assert all(b["versions"][v]["visible_pixels"] == 0 for v in VERSIONS), b["key"]
        a = amap[b["a_key"]]
        equal = {v: all(a["versions"][v][field] == b["versions"][v][field]
                        for field in ("input_sha256", "gt_sha256")) for v in VERSIONS}
        (reusable if all(equal.values()) else different).append(b)
        comparisons.append({"b_key": b["key"], "a_key": a["key"], "split": b["split"],
                            "exposure_token": b["exposure_token"], "sha_equal_by_version": equal,
                            "action": "reuse_full_image_metrics" if all(equal.values()) else "real_inference_both_versions"})
    assert all(r["visibility_class"] == "one_sided_visible" for r in one_sided)
    return amap, reusable, different, comparisons


def prepare(root):
    paths = {"A_all": root / "manifests/A_all.jsonl", "B_zero": root / "manifests/B_zero.jsonl",
             "B_one_sided": root / "manifests/B_one_sided.jsonl"}
    data = {k: read_rows(p) for k, p in paths.items()}
    _, reusable, different, comparisons = classify(data["A_all"], data["B_zero"], data["B_one_sided"])
    nonidentical_path = root / "manifests/B_zero_nonidentical.jsonl"
    write_jsonl(nonidentical_path, different)
    assert read_rows(nonidentical_path) == different, "Original B rows must be unchanged"
    reused_tokens = {r["exposure_token"] for r in reusable}
    different_tokens = {r["exposure_token"] for r in different}
    plan = {
        "status": "prepared", "schema_version": 1, "grid": list(GRID), "versions": list(VERSIONS),
        "sources": {k: {"path": str(p), "sha256": sha(p)} for k, p in paths.items()},
        "nonidentical_manifest": {"path": str(nonidentical_path), "sha256": sha(nonidentical_path)},
        "counts": {"A_all": counts(data["A_all"]), "B_zero_all": counts(data["B_zero"]),
                   "reusable": counts(reusable), "nonidentical": counts(different), "one_sided": counts(data["B_one_sided"])},
        "reusable_nonidentical_shared_physical_exposures": len(reused_tokens & different_tokens),
        "reuse_predictions": len(reusable) * len(VERSIONS) * len(GRID),
        "new_zero_predictions": len(different) * len(VERSIONS) * len(GRID),
        "new_one_sided_predictions": len(data["B_one_sided"]) * len(VERSIONS) * len(GRID),
        "matching_level_at_prepare": "frozen manifest input/GT SHA256 and physical identity; actual byte hashes rechecked during reuse",
        "reuse_destination": str(root / "runs/B_zero_reused"),
        "reuse_metrics": list(METRICS), "regional_metrics": "not reused or imputed",
        "aggregation": "mean edit variants within exposure, mean exposures within scene, equal-weight scenes; zero controls separate from B_visible",
        "source_inference_coverage_requirement": "all A_all rows, both versions, all seven canonical candidates before any reused output is written",
        "comparisons": comparisons,
    }
    write_json(root / "audit/zero_reuse_plan.json", plan)
    return plan, data, reusable, different


def frozen_plan(root):
    plan = json.loads((root / "audit/zero_reuse_plan.json").read_text())
    for ref in [*plan["sources"].values(), plan["nonidentical_manifest"]]:
        assert sha(ref["path"]) == ref["sha256"], f"Prepared source changed: {ref['path']}"
    data = {k: read_rows(ref["path"]) for k, ref in plan["sources"].items()}
    _, reusable, different, comparisons = classify(data["A_all"], data["B_zero"], data["B_one_sided"])
    assert comparisons == plan["comparisons"]
    assert read_rows(plan["nonidentical_manifest"]["path"]) == different
    return plan, data, reusable, different


def full_metrics(value):
    result = {k: value[k] for k in METRICS}
    assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in result.values()), result
    return result


def validate_source_record(root, row, version, manifest_sha, identity, experiment=None):
    path = record_path(root, row, version, experiment)
    rec = json.loads(path.read_text())
    for field in ("key", "scene", "log_token", "split", "exposure_token", "camera", "timestamp_us"):
        assert rec[field] == row[field], (str(path), field)
    assert rec["version"] == version
    assert rec["experiment"] == row["experiment"]
    assert rec["manifest_sha256"] == manifest_sha, (str(path), "manifest")
    assert rec["identity"] == identity and rec["identity"]["history"] == 0, (str(path), "identity")
    for role in ("input", "gt"):
        assert rec["source"][role + "_sha256"] == row["versions"][version][role + "_sha256"]
        assert rec["source"][role] == row["versions"][version][role]
    full_metrics(rec["input_metrics"])
    cs = {c["tau"]: c for c in rec["candidates"]}
    assert len(cs) == len(rec["candidates"]), (str(path), "duplicate tau")
    assert set(GRID) <= set(cs), (str(path), "missing canonical candidates", sorted(set(GRID) - set(cs)))
    for tau in GRID:
        assert cs[tau]["dit_calls"] == 1, (str(path), tau)
        full_metrics(cs[tau])
    return path, rec


def reuse(root, workers=4):
    plan, data, reusable, _ = frozen_plan(root)
    smoke = json.loads((root / "audit/smoke.json").read_text())
    assert smoke["status"] == "passed"
    identity = smoke["numerical_identity"]
    amap = {r["key"]: r for r in data["A_all"]}
    a_sha = plan["sources"]["A_all"]["sha256"]
    cache, missing = {}, []
    # No publication until the entire A canonical grid is confirmed complete.
    for a in data["A_all"]:
        for version in VERSIONS:
            try:
                path, rec = validate_source_record(root, a, version, a_sha, identity)
                cache[(a["key"], version)] = (path, rec, sha(path))
            except (FileNotFoundError, AssertionError, json.JSONDecodeError) as error:
                missing.append({"key": a["key"], "version": version, "reason": str(error)})
    if missing:
        write_json(root / "audit/zero_reuse_coverage.json", {"status": "awaiting_complete_A", "required_version_rows": len(data["A_all"]) * 2,
                  "valid_version_rows": len(cache), "incomplete_version_rows": len(missing), "examples": missing[:50], "new_reused_rows_written": 0})
        raise RuntimeError(f"A scan incomplete or invalid: {len(missing)} version rows; no reuse performed")

    expected = {}
    for b in reusable:
        a = amap[b["a_key"]]
        for version in VERSIONS:
            for row in (a, b):
                for role in ("input", "gt"):
                    p, h = row["versions"][version][role], row["versions"][version][role + "_sha256"]
                    assert p not in expected or expected[p] == h
                    expected[p] = h

    def verify(item):
        path, wanted = item
        actual = sha(path)
        assert actual == wanted, f"Actual source SHA mismatch: {path}"
        return path, actual

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        verified = dict(pool.map(verify, expected.items()))

    published = 0
    reused_record_refs = []
    for b in reusable:
        a = amap[b["a_key"]]
        for version in VERSIONS:
            source_path, source, source_sha = cache[(a["key"], version)]
            candidates = {c["tau"]: c for c in source["candidates"]}
            matches = {}
            for role in ("input", "gt"):
                ap, bp = a["versions"][version][role], b["versions"][version][role]
                assert verified[ap] == verified[bp]
                matches[role] = {"a_path": ap, "b_path": bp, "actual_sha256": verified[ap], "both_actual_hashes_match": True}
            reused = {k: b[k] for k in ("key", "scene", "log_token", "split", "exposure_token", "camera", "timestamp_us", "visibility_class")}
            reused.update(schema_version=1, experiment="B_zero_reused", version=version, edited=False,
                          original_experiment="B", manifest_sha256=plan["sources"]["B_zero"]["sha256"],
                          identity=source["identity"], identity_sha256=source["identity_sha256"],
                          source={k: b["versions"][version][k] for k in ("input", "gt", "input_sha256", "gt_sha256")},
                          input_metrics=full_metrics(source["input_metrics"]),
                          metric_scope="full_image_only", regional_metrics="not_computed_or_imputed", new_dit_calls=0,
                          inference_reused={"experiment": "A", "key": a["key"], "row_path": str(source_path),
                                            "row_sha256": source_sha, "source_input_gt_matching": matches,
                                            "source_manifest_sha256": a_sha, "history": 0},
                          candidates=[dict(tau=t, **full_metrics(candidates[t]), new_dit_calls=0, inference_reused=True,
                                           source_dit_calls=candidates[t]["dit_calls"], source_candidate_sha256=digest(candidates[t])) for t in GRID])
            destination = record_path(root, b, version, "B_zero_reused")
            if destination.exists():
                assert json.loads(destination.read_text()) == reused, f"Existing reused result changed: {destination}"
            else:
                write_json(destination, reused)
                published += 1
            reused_record_refs.append({"path": str(destination), "sha256": sha(destination), "source_row_path": str(source_path), "source_row_sha256": source_sha})
    receipt = {"status": "complete", "plan_sha256": sha(root / "audit/zero_reuse_plan.json"),
               "canonical_grid": list(GRID), "complete_A_version_rows": len(cache), "reused_B_rows": len(reusable),
               "reused_version_rows": len(reused_record_refs), "reused_candidates": len(reused_record_refs) * len(GRID),
               "new_dit_calls": 0, "newly_published_version_rows": published, "actual_source_paths_hashed": len(verified),
               "metric_scope": "full_image_only", "regional_metrics": "not_computed_or_imputed",
               "records": reused_record_refs}
    write_json(root / "audit/zero_reuse_receipt.json", receipt)
    return {k: v for k, v in receipt.items() if k != "records"}


def verify_reused(root, b, version, plan, identity):
    path = record_path(root, b, version, "B_zero_reused")
    r = json.loads(path.read_text())
    assert r["experiment"] == "B_zero_reused" and r["key"] == b["key"] and r["version"] == version
    assert r["new_dit_calls"] == 0 and r["metric_scope"] == "full_image_only"
    assert r["manifest_sha256"] == plan["sources"]["B_zero"]["sha256"] and r["identity"] == identity
    for role in ("input", "gt"):
        assert r["source"][role + "_sha256"] == b["versions"][version][role + "_sha256"]
    ref = r["inference_reused"]
    assert sha(ref["row_path"]) == ref["row_sha256"]
    source = json.loads(Path(ref["row_path"]).read_text())
    assert r["input_metrics"] == full_metrics(source["input_metrics"])
    c = {x["tau"]: x for x in r["candidates"]}
    s = {x["tau"]: x for x in source["candidates"]}
    assert len(c) == len(r["candidates"]) == len(GRID) and set(c) == set(GRID)
    for tau in GRID:
        assert c[tau]["new_dit_calls"] == 0 and c[tau]["source_dit_calls"] == 1
        assert full_metrics(c[tau]) == full_metrics(s[tau])
        assert c[tau]["source_candidate_sha256"] == digest(s[tau])
    return r


def aggregate(data, cohort):
    """Return scene-equal curves after averaging variants within exposure."""
    # data elements are (manifest row, version, fully validated result).
    grouped = collections.defaultdict(list)
    for row, version, record in data:
        values = {"input": full_metrics(record["input_metrics"])}
        values.update({str(c["tau"]): full_metrics(c) for c in record["candidates"] if c["tau"] in GRID})
        for split in (row["split"], "all"):
            for tau, m in values.items():
                grouped[(split, version, tau, row["scene"], row["log_token"], row["exposure_token"])].append(m)
    scene = collections.defaultdict(list)
    for (split, version, tau, name, log, token), variants in grouped.items():
        means = {m: statistics.fmean(v[m] for v in variants) for m in METRICS}
        scene[(split, version, tau, name, log)].append(dict(means, variants=len(variants), exposure_token=token))
    scene_rows = []
    global_groups = collections.defaultdict(list)
    for (split, version, tau, name, log), exposures in sorted(scene.items()):
        r = dict(cohort=cohort, split=split, version=version, tau=tau, scene=name, log_token=log,
                 n_exposures=len(exposures), n_records=sum(e["variants"] for e in exposures),
                 **{m: statistics.fmean(e[m] for e in exposures) for m in METRICS})
        scene_rows.append(r)
        global_groups[(split, version, tau)].append(r)
    global_rows = []
    for (split, version, tau), scenes in sorted(global_groups.items()):
        global_rows.append(dict(cohort=cohort, split=split, version=version, tau=tau,
                               n_scenes=len(scenes), n_logs=len({r["log_token"] for r in scenes}),
                               n_exposures=sum(r["n_exposures"] for r in scenes), n_records=sum(r["n_records"] for r in scenes),
                               **{m: statistics.fmean(r[m] for r in scenes) for m in METRICS}))
    return global_rows, scene_rows


def write_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]) if data else [])
        w.writeheader()
        w.writerows(data)


def summarize(root):
    plan, source, reusable, different = frozen_plan(root)
    receipt = json.loads((root / "audit/zero_reuse_receipt.json").read_text())
    assert receipt["status"] == "complete" and receipt["plan_sha256"] == sha(root / "audit/zero_reuse_plan.json")
    identity = json.loads((root / "audit/smoke.json").read_text())["numerical_identity"]
    data = {"zero_reused_only": [], "zero_nonidentical": [], "one_sided": []}
    missing = []
    for cohort, rows in [("zero_reused_only", reusable), ("zero_nonidentical", different), ("one_sided", source["B_one_sided"])]:
        for row in rows:
            for version in VERSIONS:
                try:
                    if cohort == "zero_reused_only":
                        result = verify_reused(root, row, version, plan, identity)
                    else:
                        expected_manifest = plan["nonidentical_manifest"]["sha256"] if cohort == "zero_nonidentical" else plan["sources"]["B_one_sided"]["sha256"]
                        _, result = validate_source_record(root, row, version, expected_manifest, identity)
                    data[cohort].append((row, version, result))
                except (FileNotFoundError, AssertionError, json.JSONDecodeError) as error:
                    missing.append({"cohort": cohort, "key": row["key"], "version": version, "reason": str(error)})
    if missing:
        write_json(root / "audit/zero_summary_coverage.json", {"status": "incomplete", "missing_or_invalid_version_rows": len(missing), "examples": missing[:50]})
        raise RuntimeError(f"Zero/one-sided supplement incomplete: {len(missing)} rows; no partial summary published")
    data["zero_all"] = data["zero_reused_only"] + data["zero_nonidentical"]
    curve, scenes = [], []
    for cohort, cohort_data in data.items():
        c, s = aggregate(cohort_data, cohort)
        curve.extend(c)
        scenes.extend(s)
    out = root / "reports/zero_edit_supplement"
    write_csv(out / "curves.csv", curve)
    write_csv(out / "per_scene.csv", scenes)
    result = {"status": "complete", "canonical_grid": list(GRID), "plan_sha256": sha(root / "audit/zero_reuse_plan.json"),
              "reuse_receipt_sha256": sha(root / "audit/zero_reuse_receipt.json"), "counts": plan["counts"],
              "cohorts": list(data), "aggregation": plan["aggregation"], "scope": "full_image_metrics_only",
              "reuse_dit_calls": 0, "reused_candidates": receipt["reused_candidates"],
              "actual_nonidentical_candidate_calls": len(different) * 2 * len(GRID),
              "actual_one_sided_candidate_calls": len(source["B_one_sided"]) * 2 * len(GRID),
              "reused_nonidentical_exposure_overlap": plan["reusable_nonidentical_shared_physical_exposures"],
              "baseline_tau_label": "input", "curves": curve,
              "artifacts": {p.name: {"path": str(p), "sha256": sha(p)} for p in [out / "curves.csv", out / "per_scene.csv"]}}
    write_json(out / "summary.json", result)
    return {k: v for k, v in result.items() if k != "curves"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "reuse", "summarize"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert args.workers > 0
    root = args.root.resolve()
    if args.command == "prepare":
        plan, _, _, _ = prepare(root)
        result = {k: v for k, v in plan.items() if k != "comparisons"}
    elif args.command == "reuse":
        result = reuse(root, args.workers)
    else:
        result = summarize(root)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
