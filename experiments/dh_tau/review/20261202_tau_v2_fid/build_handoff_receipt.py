#!/usr/bin/env python3
"""Aggregate the completed, frozen v2 bundle and its actual acceptance evidence."""
import collections
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "page"
V1 = ROOT.parent / "20261202_tau_v1"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def script_data(path):
    return json.loads(path.read_text().split("=", 1)[1].strip().removesuffix(";"))


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    generated = datetime.datetime.now(datetime.timezone.utc).isoformat()
    data = script_data(PAGE / "data_index.js")
    fid = script_data(PAGE / "data_fid.js")
    base = read(ROOT / "base_copy_receipt.json")
    exported = read(ROOT / "fid_export_receipt.json")
    latest = read(ROOT / "latest_browser_acceptance.json")
    acceptance = read(ROOT / latest["path"])
    shots = read((ROOT / latest["path"]).parent / "review_screenshots.json")
    assert acceptance["readyForHandoff"] and acceptance["pass"]
    assert all(x["status"] == "pass" for x in acceptance["checks"])
    assert fid["status"] == "complete"
    for name, digest in acceptance["sourceHashes"].items():
        assert sha(PAGE / name) == digest, name
    for source in base["baseFiles"]:
        assert sha(V1 / "page" / source["path"]) == source["sha256"], source
    assert sha(PAGE / "data_index.js") == exported["mainDataIndexSHA256"]
    assert sha(PAGE / "data_fid.js") == exported["dataFidSHA256"]
    for source in exported["sources"]:
        assert sha(ROOT.parent.parent / source["path"]) == source["sha256"], source
    for capture in shots["captures"]:
        assert sha(ROOT / capture["path"]) == capture["sha256"]
    verify = (ROOT / "verify_page_stdout.txt").read_text()
    assert "VIZ_VERIFY_PASS checks=6 warnings=0" in verify

    media = []
    for file in sorted(PAGE.rglob("*.png")):
        relative = file.relative_to(PAGE)
        original = V1 / "page" / relative
        assert original.is_file(), relative
        assert (file.stat().st_dev, file.stat().st_ino) != (original.stat().st_dev, original.stat().st_ino)
        digest = sha(file)
        assert digest == sha(original), relative
        media.append({"path": str(relative), "bytes": file.stat().st_size, "sha256": digest})
    assert len(media) == len(list((V1 / "page").rglob("*.png"))) == 318
    references = set()

    def collect(value):
        if isinstance(value, dict):
            for v in value.values():
                collect(v)
        elif isinstance(value, list):
            for v in value:
                collect(v)
        elif isinstance(value, str) and value.startswith("media/") and value.endswith(".png"):
            references.add(value)

    collect(data)
    assert references == {row["path"] for row in media}
    counts = {"single": len(data["records"]), "temporal": len(data["temporal"]["sequences"]), "controlled": len(data["controlled"]["records"])}
    selected = {"single": len(data["examples"]["singleIds"]), "temporal": len(data["examples"]["temporalIds"]), "controlled": len(data["examples"]["controlledIds"])}
    assert counts == {"single": 1635, "temporal": 48, "controlled": 24}
    assert selected == {"single": 6, "temporal": 4, "controlled": 3}
    stats = {
        "schema_version": 1, "generated_at": generated,
        "full_metadata_counts": counts, "selected_examples": selected,
        "main_scene_counts": dict(sorted(collections.Counter(x["scene"] for x in data["records"]).items())),
        "main_scene_equal_summary": data["summary"],
        "supplement_status": {key: data[key]["status"] for key in ["temporal", "controlled", "region"]},
        "media_files": len(media), "media_bytes": sum(row["bytes"] for row in media),
        "unique_referenced_media": len(references),
        "fid": {key: fid[key] for key in ["status", "protocolLabel", "featureDims", "scope", "coverage", "selection", "curves", "policies", "tradeoffs"]},
        "fid_curve_rows": len(fid["curves"]), "fid_policy_rows": len(fid["policies"]),
        "acceptance": {"browser_checks": len(acceptance["checks"]), "static_http_checks": 6,
                       "console_errors": len(acceptance["console"]), "page_errors": len(acceptance["pageErrors"]), "pass": True},
    }
    write("summary_stats.json", stats)
    write("media_integrity.json", {"generated_at": generated, "all_sha256_match_v1": True, "all_independent_inodes": True,
                                  "reference_check": "exact equality with page data_index media paths", "files": media})
    artifact_names = ["base_copy_receipt.json", "fid_export_receipt.json", "fid_data_contract.md", "build_fid_data.py",
                      "build_handoff_receipt.py", "summary_stats.json", "media_integrity.json", "verify_page_stdout.txt",
                      "latest_browser_acceptance.json", "使用说明.md", "浏览器验收.md", latest["path"],
                      str(Path(latest["path"]).parent / "review_screenshots.json")]
    receipt = {
        "schema_version": 1, "version": "20261202_tau_v2_fid", "generated_at": generated,
        "status": "complete", "entry": "page/index.html", "parent_bundle": str(V1),
        "main_source_receipt": {"path": str(V1 / "receipt.json"), "sha256": sha(V1 / "receipt.json")},
        "main_original_sources": read(V1 / "receipt.json")["main_upstream_sha256"],
        "fid_source_files": exported["sources"],
        "copy_checks": {"method": "reflink or independent copy; no hardlinks", "v1_base_files_unchanged": True,
                        "original_metadata_sha256_unchanged": True, "media_count": len(media), "media_sha256_identical": True,
                        "independent_media_inodes": True, "media_manifest": "media_integrity.json"},
        "full_metadata_counts": counts, "selected_examples": selected, "examples": data["examples"],
        "fid": {"candidate_rows": len(fid["curves"]), "policy_rows": len(fid["policies"]),
                "selection": fid["selection"], "aggregation": fid["scope"]},
        "page_sources": [{"path": "page/" + name, "sha256": sha(PAGE / name)}
                         for name in ["index.html", "styles.css", "viewer.js", "server.mjs", "data_index.js", "data_fid.js"]],
        "acceptance": {"browser_report": latest["path"], "browser_checks": len(acceptance["checks"]),
                       "static_http_stdout": "verify_page_stdout.txt", "static_http_checks": 6,
                       "screenshots": shots["captures"], "ready_for_handoff": True},
        "limitations": acceptance["notes"],
        "artifacts": [{"path": name, "sha256": sha(ROOT / name)} for name in artifact_names],
    }
    write("receipt.json", receipt)
    print(json.dumps({"status": "complete", "metadata": counts, "examples": selected, "media": len(media),
                      "browser_checks": len(acceptance["checks"]), "static_http_checks": 6, "v1_unchanged": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
