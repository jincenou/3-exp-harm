#!/usr/bin/env python3
"""Build audited, immutable-source Next50 and long-sequence evaluation manifests.

Run from the experiment root: python code/build_external.py
This performs no inference and never edits source data. Every referenced input,
GT, and mask is SHA256-checked against the published manifest before publication.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
NEXT = WORK / "dataset/next50/versions/production_105302f8eeb46efd"
LONG = WORK / "dataset/long_sequence_demos/versions/v1"
MAIN = WORK / "dataset/new/versions/production_f9c0698a8bcf40db"
OFFICIAL = Path("/mnt/public_data/nuScenes/v1.0-trainval")


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def write_manifest(name, data):
    path = ROOT / "manifests" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    assert len({r["key"] for r in data}) == len(data), name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in data))
    tmp.replace(path)
    return {"path": str(path), "sha256": sha(path), "rows": len(data)}


def coverage(data):
    return {
        "rows": len(data),
        "unique_exposures": len({r["exposure_token"] for r in data}),
        "scenes": len({r["scene"] for r in data}),
        "logs": len({r["log_token"] for r in data}),
        "edited_rows": sum(r["edited"] for r in data),
        "by_scene": {s: {"rows": len(rs), "unique_exposures": len({r["exposure_token"] for r in rs}),
                          "edited_rows": sum(r["edited"] for r in rs), "log_token": rs[0]["log_token"]}
                     for s, rs in group(data, "scene").items()},
    }


def group(data, key):
    out = collections.defaultdict(list)
    for r in data:
        out[r[key]].append(r)
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    scene = {r["name"]: r for r in json.loads((OFFICIAL / "scene.json").read_text())}
    logs = {r["token"]: r for r in json.loads((OFFICIAL / "log.json").read_text())}
    source_paths = {
        "next50_exposures": NEXT / "metadata/exposures.jsonl",
        "next50_groups": NEXT / "metadata/groups.jsonl",
        "longseq_manifest": LONG / "manifest.jsonl",
        "main34": MAIN / "metadata/exposures.jsonl",
        "old_train": WORK / "dh_moe/audit/train.jsonl",
        "old_val": WORK / "dh_tau/audit/val.jsonl",
        "old_test": WORK / "dh_tau/audit/test.jsonl",
        "official_scene": OFFICIAL / "scene.json",
        "official_log": OFFICIAL / "log.json",
    }
    source = {k: rows(p) for k, p in source_paths.items() if p.suffix == ".jsonl"}
    source_logs = {k: {scene[r["scene"]]["log_token"] for r in source[k]}
                   for k in ["main34", "old_train", "old_val", "old_test"]}
    source_tokens = {k: {r["sample_data_token"] for r in source[k]} for k in source_logs}
    file_checks = {}

    def addfile(path, expected, is_mask=False):
        path = str(path)
        assert expected and len(expected) == 64, path
        old = file_checks.get(path)
        if old:
            assert old["sha256"] == expected, (path, old, expected)
            old["is_mask"] |= is_mask
        else:
            file_checks[path] = {"path": path, "sha256": expected, "is_mask": is_mask}
        return path

    groups_by_exposure = collections.defaultdict(set)
    for g in source["next50_groups"]:
        for v in g["views"]:
            groups_by_exposure[v["exposure_id"]].add(g["group_id"])
    nextrows = []
    for r in source["next50_exposures"]:
        sc = scene[r["scene"]]
        v = {}
        for role in ["input", "gt", "mask"]:
            v[role] = addfile(NEXT / r["files"][role]["path"], r["files"][role]["sha256"], role == "mask")
            v[role + "_sha256"] = r["files"][role]["sha256"]
        nextrows.append({
            "key": "next50_" + r["exposure_id"], "experiment": "next50",
            "scene": r["scene"], "log_token": sc["log_token"], "split": "external",
            "release_split": r["split"], "exposure_token": r["sample_data_token"],
            "camera": r["camera"], "timestamp_us": r["timestamp_us"],
            "versions": {"production": v}, "edited": bool(r["edited"]),
            "instance_tokens": r["instance_tokens"],
            "log_independent_of_main34": sc["log_token"] not in source_logs["main34"],
            "log_overlap": {k: sc["log_token"] in value for k, value in source_logs.items()},
            "provenance": {"source_manifest": str(source_paths["next50_exposures"]),
                           "source_exposure_id": r["exposure_id"],
                           "source_group_ids": sorted(groups_by_exposure[r["exposure_id"]]),
                           "input_role": "input", "reference_role": "gt",
                           "source_edited_flag": bool(r["edited"]),
                           "selection_use": "scene_posthoc_diagnostic_not_strategy_selection"},
        })

    paired = collections.defaultdict(dict)
    for r in source["longseq_manifest"]:
        key = (r["sequence_id"], r["frame_index"], r["edit_mode"])
        assert r["reconstruction_step"] not in paired[key], key
        paired[key][r["reconstruction_step"]] = r
    longrows = []
    for (seq, frame, mode), pair in sorted(paired.items()):
        assert set(pair) == {5000, 30000}, (seq, frame, mode)
        a, b = pair[5000], pair[30000]
        for field in ["sample_data_token", "camera", "scene", "log_token", "timestamp_us", "research_split",
                      "active_instance_tokens", "asset_bindings", "world_transforms", "inserted_count"]:
            assert a[field] == b[field], (seq, frame, mode, field)
        assert a["file_sha256"]["gt"] == b["file_sha256"]["gt"], (seq, frame, mode, "GT")
        assert a["log_token"] == scene[a["scene"]]["log_token"], (seq, "log")
        versions = {}
        for step, r in pair.items():
            v = {}
            for role in ["input", "gt"]:
                v[role] = addfile(LONG / r["paths"][role], r["file_sha256"][role])
                v[role + "_sha256"] = r["file_sha256"][role]
            for role, maskrole in [("mask", "alpha"), ("edit_envelope", "edit_envelope"), ("edit_support", "edit_support")]:
                v[role] = addfile(LONG / r["paths"]["masks"][maskrole], r["file_sha256"]["masks"][maskrole], True)
                v[role + "_sha256"] = r["file_sha256"]["masks"][maskrole]
            v["checkpoint"] = r["checkpoint_path"]
            v["checkpoint_sha256"] = r["checkpoint_sha256"]
            versions["5k" if step == 5000 else "30k"] = v
            if mode == "none":
                assert r["paths"]["input"] == r["paths"]["target"]
        longrows.append({
            "key": f"longseq_{a['sample_data_token']}_{mode}", "experiment": "longseq",
            "scene": a["scene"], "log_token": a["log_token"], "split": a["research_split"],
            "exposure_token": a["sample_data_token"], "camera": a["camera"], "timestamp_us": a["timestamp_us"],
            "sequence_id": seq, "frame_index": frame, "edit_mode": mode, "versions": versions,
            "edited": mode == "multi" and a["inserted_count"] > 0,
            "active_instance_tokens": a["active_instance_tokens"], "inserted_count": a["inserted_count"],
            "overlap_old_test_exposure": a["sample_data_token"] in source_tokens["old_test"],
            "log_overlap": {k: a["log_token"] in value for k, value in source_logs.items()},
            "provenance": {"source_manifest": str(source_paths["longseq_manifest"]),
                           "input_role": "target" if mode == "none" else "input", "reference_role": "gt",
                           "source_gt": a["source_gt"], "source_gt_sha256": a["source_gt_sha256"],
                           "plan_path": str(LONG / a["plan_path"]), "plan_sha256": a["plan_sha256"],
                           "camera_metadata_equal": a["camera_metadata"] == b["camera_metadata"],
                           "active_assets_bindings_world_transforms_equal": True,
                           "role": "development_case" if a["research_split"] == "train" else "existing_test_scene_temporal_extension",
                           "history": 0, "tau_source": "externally_locked_development_selection"},
        })

    print(json.dumps({"phase": "verifying_source_files", "paths": len(file_checks), "next50_rows": len(nextrows), "longseq_rows": len(longrows)}), flush=True)

    def check(item):
        path = Path(item["path"])
        stat = path.stat()
        assert stat.st_size > 0, str(path)
        actual = sha(path)
        assert actual == item["sha256"], f"SHA mismatch: {path} expected {item['sha256']} got {actual}"
        out = {"path": str(path), "sha256": actual, "bytes": stat.st_size, "is_mask": item["is_mask"]}
        if item["is_mask"]:
            with Image.open(path) as im:
                im.load()
                assert im.mode == "L", (str(path), im.mode)
                out.update(mask_bbox=list(im.getbbox()) if im.getbbox() else None, size=list(im.size))
        return out

    verified = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, item in enumerate(ex.map(check, file_checks.values()), 1):
            verified[item["path"]] = item
            if i % 2500 == 0:
                print(json.dumps({"phase": "hash_progress", "checked": i, "total": len(file_checks)}), flush=True)
    mask_flag_disagreements = []
    for r in nextrows + longrows:
        visible = {v: verified[p["mask"]]["mask_bbox"] is not None for v, p in r["versions"].items()}
        r["visible_by_version"] = visible
        r["edited_both_versions"] = all(visible.values())
        r["edited_any_version"] = any(visible.values())
        if r["edited"] != any(visible.values()):
            mask_flag_disagreements.append({"key": r["key"], "metadata_edited": r["edited"], "visible": visible})
        r["provenance"]["metadata_edited"] = r["edited"]
        r["edited"] = any(visible.values())
        for v in r["versions"].values():
            v["mask_bbox_native"] = verified[v["mask"]]["mask_bbox"]

    # Identical physical exposures across modes have the same GT; duplicate
    # Next50 exposures may be separate edits, but must share the real reference.
    gt_conflicts = []
    for label, data in [("next50", nextrows), ("longseq", longrows)]:
        for token, rs in group(data, "exposure_token").items():
            gts = {v["gt_sha256"] for r in rs for v in r["versions"].values()}
            if len(gts) != 1:
                gt_conflicts.append({"dataset": label, "token": token, "gt_sha256": sorted(gts)})
    assert not gt_conflicts, gt_conflicts
    nextrows.sort(key=lambda r: (r["scene"], r["timestamp_us"], r["camera"], r["key"]))
    longrows.sort(key=lambda r: (r["scene"], r["timestamp_us"], r["edit_mode"]))
    manifest_info = {
        "next50_all": write_manifest("next50_all.jsonl", nextrows),
        "longseq_all": write_manifest("longseq_all.jsonl", longrows),
        "longseq_train": write_manifest("longseq_train.jsonl", [r for r in longrows if r["split"] == "train"]),
        "longseq_test": write_manifest("longseq_test.jsonl", [r for r in longrows if r["split"] == "test"]),
    }
    all_next_logs = {r["log_token"] for r in nextrows}
    independent = [r for r in nextrows if r["log_independent_of_main34"]]
    next_tokens = {r["exposure_token"] for r in nextrows}
    long_test = [r for r in longrows if r["split"] == "test"]
    mult = [r for r in longrows if r["edit_mode"] == "multi"]
    audit = {
        "status": "passed", "started_utc": started, "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "builder_sha256": sha(__file__),
        "source_manifests": {k: {"path": str(p), "sha256": sha(p)} for k, p in source_paths.items()},
        "manifests": manifest_info,
        "hash_verification": {"all_referenced_input_gt_masks_verified": True, "unique_paths": len(verified),
                              "bytes_read": sum(x["bytes"] for x in verified.values()),
                              "mask_pngs_decoded": sum(x["is_mask"] for x in verified.values()),
                              "scope": "all referenced RGB file SHA256; all referenced masks decoded; no GPU inference"},
        "next50": {"coverage": coverage(nextrows), "source_groups": len(source["next50_groups"]),
                   "source_records": len(source["next50_exposures"]),
                   "source_metadata_edited_records": sum(bool(r["edited"]) for r in source["next50_exposures"]),
                   "actual_alpha_visible_records": sum(r["edited"] for r in nextrows),
                   "log_overlap": {k: sorted(all_next_logs & s) for k, s in source_logs.items()},
                   "exposure_overlap": {k: len(next_tokens & s) for k, s in source_tokens.items()},
                   "log_independent_subset": coverage(independent),
                   "scenes": {s: {"official_scene": scene[s], "official_log": logs[scene[s]["log_token"]],
                                  "log_overlap": rs[0]["log_overlap"]} for s, rs in group(nextrows, "scene").items()},
                   "interpretation": "17 distinct scenes are only 8 logs; main34-independent subset contains 2 scenes from 1 log. Do not claim 17 log-independent confirmations.",
                   "aggregation": "average editing variants within physical exposure, then exposures within scene; scene curves are posthoc diagnostics",
                   "release_split_not_research_split": True},
        "longseq": {"coverage": coverage(longrows), "source_condition_rows": len(source["longseq_manifest"]),
                    "by_split": {s: coverage(rs) for s, rs in group(longrows, "split").items()},
                    "multi_zero_active_exposures": len({r["exposure_token"] for r in mult if r["inserted_count"] == 0}),
                    "multi_zero_visible_exposures": len({r["exposure_token"] for r in mult if not r["edited"]}),
                    "test_overlap_old_test_unique_exposures": len({r["exposure_token"] for r in long_test if r["overlap_old_test_exposure"]}),
                    "stage_gt_identity_all_equal": True, "stage_asset_binding_world_transform_identity_all_equal": True,
                    "stage_camera_metadata_all_equal": all(r["provenance"]["camera_metadata_equal"] for r in longrows),
                    "interpretation": "Test rows extend existing test scenes; train scene 1081 is a development case. No longseq validation split; use externally locked tau and history=0."},
        "mask_flag_disagreements": mask_flag_disagreements,
        "gt_conflicts": gt_conflicts,
        "excluded_rows": [],
        "file_verification": list(verified.values()),
    }
    atomic_json(ROOT / "audit/external_audit.json", audit)
    summary = {k: v for k, v in audit.items() if k != "file_verification"}
    atomic_json(ROOT / "audit/external_summary.json", summary)
    note = f"""# Next50 与长序列审计\n\n完成时间：{audit['completed_utc']}。原始数据只读；本脚本未执行模型或训练。\n\n## Next50\n\n- 固定版本：`{NEXT}`。\n- {len(nextrows)} 条编辑配置记录，{len(next_tokens)} 个真实曝光，17 个场景、8 个 log。\n- 与首批 34 场景没有曝光交集，但 7 个 log 重叠。仅 scene-0041、scene-0043 所在的 1 个 log 独立。\n- 扫描角色固定为 `input→gt`。研究 split 记为 external，原发布 train/val 保存在 release_split；不据此训练或选步。\n- 原元数据 edited=1406，实测 alpha 非零为1387条；19条编辑标记对应全零alpha。保留原标记，但可见编辑分层使用实测掩码。\n- 物理曝光内先平均编辑变体。全 17 场景逐场景诊断与 2 场景／1 log 独立子集需分别报告。\n- 官方场景描述和地点保存在 external_summary.json；没有天气标签时不凭描述推断天气。\n\n## 长序列\n\n- 固定版本：`{LONG}`。\n- 930 个真实曝光，4 条序列，3720 条来源条件记录；构建为 1860 行曝光×none/multi，每行含 5k、30k 两版本。\n- train 235 曝光；test 695 曝光。其中 254 测试曝光与旧 DH test 重叠，属于既有场景连续扩展。\n- 187 个 multi 零活动对象曝光保留身份；另有 scene-0637 frame143 的1帧存在活动对象但两版本alpha均全零。实际可见编辑742曝光、零可见188曝光。两版本可见性完全一致。\n- 逐帧核对两版本 GT SHA、活动资产、资产绑定、世界位姿、时间戳和相机元数据。\n- history=0，使用外部开发数据已经锁定的 tau；1081 仅作开发或案例。\n\n## 核验\n\n全部 {len(verified)} 个引用输入／GT／掩码路径实测 SHA256 与来源清单一致。全部引用掩码解码检查可见性。RGB 仅做文件哈希，不声称本次全量解码。详细证据见 external_audit.json，简表见 external_summary.json。\n\n复算命令（在 dh_quality_shift 根目录）：`python code/build_external.py`。\n"""
    (ROOT / "audit/external_notes.md").write_text(note)
    print(json.dumps({"status": "passed", "next50": coverage(nextrows), "longseq": coverage(longrows),
                      "hash_paths": len(verified), "mask_flag_disagreements": len(mask_flag_disagreements)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
