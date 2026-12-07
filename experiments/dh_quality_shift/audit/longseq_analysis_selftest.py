#!/usr/bin/env python3
"""Independent temporary-fixture checks; never writes formal experiment rows."""
import copy
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
import analyze_longseq as module

common = module.common
checks = []
with tempfile.TemporaryDirectory(prefix="dh_longseq_fixture_", dir="/tmp") as td:
    root = Path(td)
    (root / "manifests").mkdir()
    (root / "audit").mkdir()
    try:
        module.analyze(root)
        raise AssertionError("absent lock accepted")
    except ValueError as error:
        assert "Missing audit/longseq_selection" in str(error)
    checks.append("missing external policy lock rejects analysis before output")
    grid = [100, 250, 350]
    a = dict(a=100, b=350, c=250, selection_split="val", grid=grid)
    b = dict(a=250, b=100, c=250, selection_split="val", grid=grid)
    common.write_json(root / "audit/selection_A.json", a)
    common.write_json(root / "audit/selection_B.json", b)
    lock = dict(status="locked", history=0, taus=grid,
                source_A_sha256=common.sha(root / "audit/selection_A.json"),
                source_B_sha256=common.sha(root / "audit/selection_B.json"),
                policy_by_mode={"none": a, "multi": b})
    common.write_json(root / "audit/longseq_selection.json", lock)
    identity = {"history": 0, "fixture_only": True}
    common.write_json(root / "audit/smoke.json", {"status": "passed", "numerical_identity": identity})
    entries = []
    specs = [("test", "s1", True, 1, True, 0), ("test", "s1", False, 0, False, .4),
             ("test", "s2", False, 1, False, .8), ("train", "s3", True, 1, False, .3)]
    for i, (split, scene, visible, active, old, offset) in enumerate(specs):
        for mode in ("none", "multi"):
            versions = {}
            for version in ("5k", "30k"):
                versions[version] = dict(input=str(root / f"{i}_{mode}_{version}.png"),
                                         input_sha256=hashlib.sha256(f"{i}_{mode}_{version}".encode()).hexdigest(),
                                         gt=str(root / f"gt{i}.png"), gt_sha256=hashlib.sha256(f"gt{i}".encode()).hexdigest())
            entries.append(dict(key=f"long_{i}_{mode}", experiment="longseq", scene=scene, log_token=scene + "log",
                                split=split, exposure_token=str(i), camera="CAM_FRONT", timestamp_us=i,
                                sequence_id=scene, frame_index=i, overlap_old_test_exposure=old, edit_mode=mode,
                                versions=versions, edited=visible and mode == "multi",
                                visible_by_version={v: visible and mode == "multi" for v in versions},
                                inserted_count=active if mode == "multi" else 0))
    manifest = root / "manifests/longseq_all.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in entries))
    manifest_sha = common.sha(manifest)
    jobs = []
    for row in entries:
        i = int(row["exposure_token"])
        offset = specs[i][-1] + (.1 if row["edit_mode"] == "multi" else 0)
        for version, source in row["versions"].items():
            curve = {100: .1, 250: .3, 350: .9} if version == "30k" else {100: .2, 250: .4, 350: .8}
            baseline = .6 + offset
            job = {k: row[k] for k in ("key", "experiment", "scene", "log_token", "split", "exposure_token", "camera", "timestamp_us", "edit_mode")}
            job.update(version=version, source=source, identity=identity, identity_sha256=common.canonical_sha(identity),
                       manifest_sha256=manifest_sha, regions={"background_box": None, "asset_box": None},
                       input_metrics={"lpips": baseline, "psnr": 25 - baseline, "ssim": 1 - baseline / 5},
                       candidates=[dict(tau=t, lpips=curve[t] + offset, psnr=25 - curve[t] - offset,
                                        ssim=1 - (curve[t] + offset) / 5, dit_calls=1) for t in grid])
            stem = hashlib.sha256(row["key"].encode()).hexdigest()[:24]
            path = root / "runs/longseq" / row["split"] / "rows" / f"{stem}_{version}.json"
            common.write_json(path, job)
            jobs.append(path)
    last = jobs[-1]
    raw = last.read_bytes()
    last.unlink()
    try:
        module.analyze(root)
        raise AssertionError("missing row accepted")
    except FileNotFoundError:
        pass
    assert not (root / "reports/longseq/summary.json").exists()
    last.write_bytes(raw)
    checks.append("missing either version/mode output rejects analysis before report publication")
    job = json.loads(last.read_text())
    saved = copy.deepcopy(job)
    job["candidates"].pop()
    common.write_json(last, job)
    try:
        module.analyze(root)
        raise AssertionError("missing locked tau accepted")
    except ValueError as error:
        assert "Incomplete coverage" in str(error)
    common.write_json(last, saved)
    checks.append("every locked candidate is required for every row/version")
    summary = module.analyze(root)
    assert summary["coverage"]["all"]["physical_exposures"] == 4 and summary["manifest_mode_rows"] == 8
    assert summary["coverage"]["all"]["visible_edit_exposures"] == 2
    assert summary["coverage"]["all"]["zero_visible_exposures"] == 2
    assert summary["coverage"]["all"]["no_active_object_exposures"] == 1
    assert summary["coverage"]["all"]["active_but_invisible_exposures"] == 1
    checks.append("modes remain paired; visibility, zero-active, active-invisible counts remain distinct")
    none = next(r for r in summary["cohorts"] if r["split"] == "test" and r["edit_mode"] == "none" and r["cohort"] == "all")
    multi = next(r for r in summary["cohorts"] if r["split"] == "test" and r["edit_mode"] == "multi" and r["cohort"] == "all")
    assert none["external_a"] == 100 and none["external_b"] == 350
    assert multi["external_a"] == 250 and multi["external_b"] == 100
    assert math.isclose(none["effects"]["gain_vs_joint"], -.1, abs_tol=1e-12)
    assert math.isclose(multi["effects"]["gain_vs_joint"], .1, abs_tol=1e-12)
    assert not none["selected_on_longseq"]
    checks.append("none uses A and multi uses B even when locked policy loses on longseq; no reselection")
    score = next(r for r in none["policy_scores"] if r["version"] == "30k" and r["policy"] == "a_from_external_production")
    assert math.isclose(score["lpips"], .6, abs_tol=1e-12), score
    checks.append("scene-equal 0.6 differs from frame-pooled 0.5 on unequal-length fixture")
    nvis = next(r for r in summary["cohorts"] if r["split"] == "test" and r["edit_mode"] == "none" and r["cohort"] == "visible_edit_exposures")
    mvis = next(r for r in summary["cohorts"] if r["split"] == "test" and r["edit_mode"] == "multi" and r["cohort"] == "visible_edit_exposures")
    assert nvis["n_exposures"] == mvis["n_exposures"] == 1
    assert all(math.isclose(x["lpips_multi_minus_none"], .1, abs_tol=1e-12) for x in summary["same_visible_exposure_mode_comparison"])
    checks.append("visible-mode comparison uses exactly shared exposures and full-image metrics")
    lock["policy_by_mode"]["none"]["b"] = 100
    common.write_json(root / "audit/longseq_selection.json", lock)
    try:
        module.analyze(root)
        raise AssertionError("modified local policy accepted")
    except ValueError as error:
        assert "policy differs" in str(error)
    checks.append("local longseq policy tampering rejected against hashed external selection")

proof = dict(status="passed", scope="temporary synthetic fixtures only; no formal longseq results generated or read",
             checks=checks, analysis_code_sha256=common.sha(CODE / "analyze_longseq.py"),
             shared_analysis_code_sha256=common.sha(CODE / "analyze_shift.py"), fixture_code_sha256=common.sha(__file__))
common.write_json(CODE.parent / "audit/longseq_analysis_selftest.json", proof)
print(json.dumps(proof, indent=2, ensure_ascii=False))
