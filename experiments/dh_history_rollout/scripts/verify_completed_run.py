#!/usr/bin/env python3
"""Independent, read-only inference/metric receipt audit; no model is imported.

Optionally wait for the existing execution queue. Only this audit's status/result
and a marked section in the delivery checklist are written. Source journals are
never repaired, truncated, regenerated or evaluated by this program.
"""
import argparse
from collections import Counter, defaultdict
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import struct
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ["A0", "A1", "A2", "A3", "restart", "clean", "sham", "perturb"]
METHODS = ["input", *BRANCHES]
COMPARISONS = [("A3", "restart"), ("A3", "clean"), ("clean", "sham"),
               ("perturb", "clean"), ("perturb", "sham")]
IDENTITY_FIELDS = ["sequence_id", "frame_index", "scene", "log_token", "camera", "sample_data_token",
                   "timestamp_us", "research_split", "reconstruction_step", "edit_mode"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(value, canonical=False):
    options = dict(sort_keys=True, allow_nan=False)
    if canonical:
        options.update(separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(json.dumps(value, **options).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read_jsonl(path):
    raw = path.read_bytes()
    require(not raw or raw.endswith(b"\n"), f"Uncommitted final journal line: {path}")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


class Hashes:
    def __init__(self):
        self.values = {}
        self.paths = set()
        self.bytes = 0

    def sha(self, path, expected=None):
        path = Path(path).resolve()
        st = path.stat()
        signature = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        if signature not in self.values:
            with path.open("rb") as handle:
                self.values[signature] = hashlib.file_digest(handle, "sha256").hexdigest()
            after = path.stat()
            require(signature == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
                    f"File changed while hashing: {path}")
            self.bytes += st.st_size
        self.paths.add(str(path))
        actual = self.values[signature]
        require(expected is None or expected == actual, f"SHA mismatch: {path}")
        return actual


def png_header(path, size):
    with Path(path).open("rb") as f:
        head = f.read(29)
    require(head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR", f"Not PNG: {path}")
    require(list(struct.unpack(">II", head[16:24])) == size and head[24:26] == b"\x08\x02",
            f"Not expected RGB8 PNG dimensions: {path}")


def positions(rows, protocol, branch):
    d = dict(protocol["diagnostics"])
    d.update(d.get("sequence_overrides", {}).get(rows[0]["sequence_id"], {}))
    n = len(rows)
    restart = int(d.get("restart_index", math.floor(n * d["restart_fraction"])))
    fork = int(d.get("perturb_index", math.floor(n * d["perturb_fraction"])))
    require(restart >= 4 and n - restart >= 5, "Invalid preregistered restart")
    require(fork >= 4 and n - fork >= d["minimum_followup_frames"] > 4, "Invalid followup")
    start = restart if branch == "restart" else fork if branch in ["clean", "sham", "perturb"] else 0
    stop = min(n, start + d.get("followup_frames", n)) if branch in ["clean", "sham", "perturb"] else n
    return start, stop, d


def expected_history(branch, rows, position, start, generated, initial):
    if branch == "A0":
        return []
    if branch in ["A1", "A2"]:
        if position - start < 4:
            return []
        role = "gt" if branch == "A1" else "input"
        return [rows[position - lag]["paths"][role] for lag in range(1, 5)]
    queue = initial + generated
    return list(reversed(queue[-4:])) if len(queue) >= 4 else []


def load_manifest(path):
    groups = defaultdict(list)
    for i, row in enumerate(read_jsonl(path), 1):
        row["manifest_line"] = i
        for role in ["input", "target", "gt"]:
            row["paths"][role] = str((path.parent / row["paths"][role]).resolve())
        row["paths"]["masks"] = {role: str((path.parent / value).resolve())
                                  for role, value in row["paths"].get("masks", {}).items()}
        groups[(row["sequence_id"], row["reconstruction_step"], row["edit_mode"])].append(row)
    for key, rows in groups.items():
        rows.sort(key=lambda r: r["frame_index"])
        require([r["frame_index"] for r in rows] == list(range(len(rows))), f"Bad frame coverage {key}")
        for field in ["scene", "log_token", "camera", "research_split"]:
            require(len({r[field] for r in rows}) == 1, f"Mixed {field}: {key}")
        for before, after in zip(rows, rows[1:]):
            require(after["timestamp_us"] > before["timestamp_us"] and after.get("gap_before") in
                    [None, False, "none", "contiguous", "adjacent_sample_data_next"], f"Unresolved gap: {key}")
    return dict(groups)


def branch_dir(root, key, branch):
    return root / key[0] / f"step{key[1]}" / key[2] / branch


def verify_seed(directory, initial, start, d, branch, hashes, size):
    from PIL import Image, ImageChops
    lag = d["history_lag"]
    source = Path(initial[-lag])
    destination = directory / "history_seed" / f"lag{lag}.png"
    metadata = json.loads((directory / "perturbation.json").read_text())
    delta = d["delta_rgb_8bit"] if branch == "perturb" else [0, 0, 0]
    box = [math.floor(d["region_xyxy"][0] * size[0]), math.floor(d["region_xyxy"][1] * size[1]),
           math.ceil(d["region_xyxy"][2] * size[0]), math.ceil(d["region_xyxy"][3] * size[1])]
    require(Path(metadata["source"]).resolve() == source.resolve() and
            Path(metadata["destination"]).resolve() == destination.resolve(), "Incorrect intervention source/destination")
    require(metadata["box_xyxy_pixels"] == box and metadata["delta_rgb_8bit"] == delta and
            metadata["fork_position"] == start and metadata["source_lag"] == lag and
            metadata["first_position_original_image_absent"] == start + 5 - lag, "Intervention metadata mismatch")
    with Image.open(source) as im:
        expected = im.convert("RGB")
    channels = [channel.point([min(255, max(0, v + offset)) for v in range(256)])
                for channel, offset in zip(expected.crop(box).split(), delta)]
    expected.paste(Image.merge("RGB", channels), box)
    with Image.open(destination) as im:
        actual = im.convert("RGB")
        require(actual.size == tuple(size) and ImageChops.difference(expected, actual).getbbox() is None,
                "Intervention RGB differs from the registered one-image local change")
    hashes.sha(destination)
    initial[-lag] = str(destination.resolve())


def verify_inference(args, protocol, groups, hashes):
    protocol_sha, manifest_sha = digest(protocol, True), hashes.sha(args.manifest)
    counts = Counter()
    predictions, ranges = {}, {}
    signatures = set()
    for name, expected in protocol["code_sha256"].items():
        path = ROOT / "scripts" / name if not name.startswith("official_") else (
            ROOT.parent / "diffusion_harmonizer/official/src" / name.removeprefix("official_"))
        hashes.sha(path, expected)
    for key, rows in sorted(groups.items()):
        for row in rows:
            hashes.sha(row["paths"]["gt"], row["file_sha256"]["gt"])
        by_branch = {}
        for branch in BRANCHES:
            directory = branch_dir(args.predictions, key, branch)
            header = json.loads((directory / "run.json").read_text())
            summary = json.loads((directory / "summary.json").read_text())
            journal = read_jsonl(directory / "predictions.jsonl")
            start, stop, d = positions(rows, protocol, branch)
            expected = list(range(start, stop))
            ranges[(*key, branch)] = expected
            require(header["protocol_sha256"] == protocol_sha and header["manifest_sha256"] == manifest_sha and
                    header["model_sha256"] == protocol["model_sha256"], f"Run identity mismatch: {directory}")
            require(header["key"] == list(key) and header["branch"] == branch and
                    header["start_position"] == start and header["end_position_exclusive"] == stop and
                    header["total_window_frames"] == len(rows) and header["expected_frame_indices"] == expected,
                    f"Incorrect preregistered branch range: {directory}")
            require(header["selected_rows_sha256"] == digest(rows, True), f"Selected rows changed: {directory}")
            require(header["runner_sha256"] == protocol["code_sha256"]["run_inference.py"] and
                    header["history_protocol_sha256"] == protocol["code_sha256"]["history_protocol.py"] and
                    header["upstream_model_source_sha256"] == protocol["code_sha256"]["official_pix2pix_turbo_harmonizer.py"] and
                    header["execution_signature"]["code_sha256"] == protocol["code_sha256"], "Frozen source mismatch")
            signatures.add(digest(header["execution_signature"]))
            require(header["burn_in"] == (0 if branch in ["clean", "sham", "perturb"] else 4), "Burn-in mismatch")
            require(header["diagnostics"] == (d if branch in BRANCHES[4:] else None), "Diagnostic protocol mismatch")
            require(summary["status"] == "complete" and summary["branch"] == branch and
                    summary["committed_frames"] == summary["expected_frames"] == len(expected) and
                    summary["protocol_sha256"] == protocol_sha and summary["start_position"] == start and
                    summary["end_position_exclusive"] == stop, f"Incomplete branch: {directory}")
            require([r["position"] for r in journal] == expected and [r["frame_index"] for r in journal] == expected,
                    f"Missing, duplicated or reordered positions: {directory}")
            require({p.name for p in directory.glob("*.png")} == {f"{i:06d}.png" for i in expected}, "Unexpected or missing PNG")
            original = [by_branch["A3"][i]["output_path"] for i in range(start - 4, start)] if branch in ["clean", "sham", "perturb"] else []
            require([str(Path(r["path"]).resolve()) for r in header["initial_history"]] == original, "Incorrect fork history")
            for source in header["initial_history"]:
                hashes.sha(source["path"], source["sha256"])
            initial = original.copy()
            if "width" in rows[0] and "height" in rows[0]:
                size = [rows[0]["width"], rows[0]["height"]]
            else:
                from PIL import Image
                with Image.open(rows[0]["paths"]["gt"]) as reference:
                    size = list(reference.size)
            if branch in ["sham", "perturb"]:
                verify_seed(directory, initial, start, d, branch, hashes, size)
                counts["registered_interventions_verified"] += 1
            generated = []
            by_branch[branch] = {}
            for record, position in zip(journal, expected):
                row = rows[position]
                require(all(record[f] == row[f] for f in IDENTITY_FIELDS), f"Exposure identity mismatch: {directory}/{position}")
                output = directory / f"{position:06d}.png"
                require(Path(record["output_path"]).resolve() == output.resolve(), "Foreign output path")
                hashes.sha(output, record["output_sha256"])
                png_header(output, size)
                counts["output_hashes_checked"] += 1
                require(record["original_size"] == size and record["branch"] == branch and
                        record["protocol_sha256"] == protocol_sha and not record["is_smoke_invocation"], "Prediction protocol mismatch")
                input_path = Path(record["input"]["path"]).resolve()
                require(input_path == Path(row["paths"]["input"]), "Current input changed")
                hashes.sha(input_path, row["file_sha256"]["input"])
                require(record["input"]["sha256"] == row["file_sha256"]["input"], "Recorded input SHA mismatch")
                references = expected_history(branch, rows, position, start, generated, initial)
                require([str(Path(r["path"]).resolve()) for r in record["history"]] == references,
                        f"Causal history mismatch: {directory}/{position}")
                for lag, source in enumerate(record["history"], 1):
                    actual = hashes.sha(source["path"], source["sha256"])
                    if branch in ["A1", "A2"]:
                        role = "gt" if branch == "A1" else "input"
                        require(actual == rows[position - lag]["file_sha256"][role], "Wrong source-role history SHA")
                require(record["history_lags_seconds"] == [(row["timestamp_us"] - rows[position-lag]["timestamp_us"]) / 1e6
                        for lag in range(1, len(references)+1)], "History time offsets mismatch")
                shape = [1, 3, 1 + len(references), 576, 1024]
                require(record["input_shape"] == record["output_shape"] == shape and record["dit_forward_count"] == 1,
                        "Wrong V=1/V=5 shape or DiT forward count")
                require(record["vae_encode_rng"] and not any(x["cpu_rng_changed"] or x["cuda_rng_changed"]
                        for x in record["vae_encode_rng"]), "Unexpected VAE RNG consumption")
                seed = int(digest([protocol["inference"]["seed"], row["sequence_id"], row["sample_data_token"],
                                   row["timestamp_us"]], True)[:15], 16)
                feedback = 0 if branch == "A0" else position - 3 if original else max(0, position-start-3)
                require(record["seed"] == seed and record["feedback_count"] == feedback and
                        record["branch_frames_processed"] == position-start+1 and
                        record["relative_time_s"] == (row["timestamp_us"]-rows[0]["timestamp_us"]) / 1e6, "Seed/feedback/time mismatch")
                require(record["inserted_count"] == row["inserted_count"] and record["events"] == row["events"], "Event metadata mismatch")
                if branch == "A3" and position >= 4:
                    counts["A3_post_startup_history_checked"] += 1
                    counts["A3_event_frames_without_reset"] += bool(row["events"])
                    counts["A3_zero_insert_frames_without_reset"] += row["inserted_count"] == 0
                if branch in ["clean", "sham"]:
                    require(record["output_sha256"] == by_branch["A3"][position]["output_sha256"], "Clean/sham differs from A3")
                    counts["clean_sham_vs_A3_bitwise_checks"] += 1
                if branch in ["A1", "A2", "A3"] and position < 4:
                    require(record["output_sha256"] == by_branch["A0"][position]["output_sha256"], "First-four outputs differ")
                    counts["first_four_pairwise_SHA_checks"] += 1
                generated.append(str(output.resolve()))
                by_branch[branch][position] = record
                predictions[(*key, position, branch)] = {f: record[f] for f in
                    ["output_sha256", "protocol_sha256", "seed", "branch", "feedback_count"]}
                counts[branch] += 1
            hashes.sha(directory / "predictions.jsonl")
            counts["complete_branches"] += 1
        print(json.dumps({"verified_inference_group": list(key), "outputs_so_far": counts["output_hashes_checked"]}), flush=True)
    require(len(signatures) == 1, "Mixed runtime execution signatures")
    require(counts["output_hashes_checked"] == args.expect_forward_count, "Forward count differs from registered plan")
    return dict(counts), predictions, ranges


def verify_metrics(args, protocol, groups, predictions, ranges, hashes):
    protocol_sha, manifest_sha = digest(protocol, True), hashes.sha(args.manifest)
    seen, rows_count = set(), Counter()
    identities, flow_tokens, flow_coverage, shared_values = set(), {}, defaultdict(set), {}
    receipts_count = 0
    for shard in sorted(args.evaluations.iterdir()):
        if not shard.is_dir():
            continue
        identity = json.loads((shard / "identity.json").read_text())
        require(identity["manifest_sha256"] == manifest_sha and identity["protocol_sha256"] == protocol_sha and
                identity["protocol_file_sha256"] == hashes.sha(args.protocol), "Evaluation manifest/protocol mismatch")
        require(identity["metric_protocol"] == protocol["metric_protocol"] and not identity["allow_partial"], "Wrong metric protocol/partial mode")
        hashes.sha(ROOT / "scripts/evaluate.py", identity["evaluate_sha256"])
        hashes.sha(ROOT / "scripts/metric_utils.py", identity["metric_utils_sha256"])
        common = {k: identity.get(k) for k in ["metric_protocol", "evaluate_sha256", "metric_utils_sha256", "torch",
                  "torchvision", "numpy", "Pillow", "raft_weight_sha256", "vgg_weight_sha256", "lpips_identity"]}
        identities.add(digest(common))
        identity_sha = digest(identity)
        all_receipt = json.loads((shard / "all_receipt.json").read_text())
        require(all_receipt["evaluation_identity_sha256"] == identity_sha and all_receipt["complete_requested_stage"] and
                not all_receipt["missing_predictions"] and not all_receipt["engineering_only"] and
                set(all_receipt["methods"]) == set(METHODS) and all(r["complete"] for r in all_receipt["diagnostics"]),
                f"Incomplete evaluation shard: {shard}")
        flow_complete = json.loads((shard / "flow_complete.json").read_text())
        require(flow_complete["evaluation_identity_sha256"] == identity_sha, "Flow receipt identity mismatch")
        shard_pairs, shard_groups = set(), set()
        for stage in ["quality", "temporal", "diagnostics"]:
            for path in sorted((shard / stage).rglob("*.jsonl")):
                receipt = json.loads(path.with_suffix(".receipt.json").read_text())
                require(receipt["evaluation_identity_sha256"] == identity_sha, f"Receipt identity mismatch: {path}")
                hashes.sha(path, receipt["sha256"])
                records = read_jsonl(path)
                require(receipt["rows"] == len(records) and receipt["keys"] == [[r["sequence_id"], r["reconstruction_step"],
                        r["edit_mode"], r["frame_index"]] for r in records], f"Receipt row/key mismatch: {path}")
                receipts_count += 1
                for record in records:
                    key = (record["sequence_id"], record["reconstruction_step"], record["edit_mode"])
                    require(key in groups, f"Unexpected metric condition: {key}")
                    shard_groups.add(key)
                    position = record["frame_index"]
                    row = groups[key][position]
                    require(all(record[f] == row[f] for f in IDENTITY_FIELDS), "Metric physical identity mismatch")
                    require(identity["split"] == row["research_split"], "Mixed research split")
                    phase = "startup" if position < 4 else ["early", "middle", "late"][min(2, (position-4)*3 // max(1, len(groups[key])-4))]
                    require(record["phase"] == phase and record["relative_time_s"] ==
                            (row["timestamp_us"]-groups[key][0]["timestamp_us"])/1e6 and
                            record["events"] == row["events"] and record["inserted_count"] == row["inserted_count"],
                            "Metric phase/time/event metadata mismatch")
                    method = record.get("method", record.get("comparison"))
                    unique = (stage, *key, position, method)
                    require(unique not in seen, f"Duplicated metric: {unique}")
                    seen.add(unique)
                    rows_count[stage] += 1
                    if stage in ["quality", "temporal"] and method != "input":
                        expected = predictions[(*key, position, method)]
                        require(record["prediction_identity"] == {k: expected[k] for k in
                                ["output_sha256", "protocol_sha256", "seed", "branch"]} and
                                record["feedback_count"] == expected["feedback_count"], "Metric prediction identity mismatch")
                    if stage == "temporal":
                        require(record["previous_frame_index"] == position-1, "Temporal metrics skipped an exposure")
                        before = groups[key][position-1]
                        require(record["dt_s"] == (row["timestamp_us"]-before["timestamp_us"]) / 1e6, "Wrong temporal dt")
                        pair = (key[0], before["sample_data_token"], row["sample_data_token"])
                        shard_pairs.add(pair)
                        token = record["flow_cache_token"]
                        require(pair not in flow_tokens or flow_tokens[pair] == token, "GT flow token differs across method/stage/edit")
                        flow_tokens[pair] = token
                        flow_coverage[pair].add((key[1], key[2], method))
                        # This checks shared motion/validity metadata, not whether a
                        # particular method has a better quality/TWE result.
                        for region, metric in record["metrics"].items():
                            values = tuple(metric.get(x) for x in ["gt_warp_residual_l1", "valid_pixels",
                                "region_pixels", "valid_fraction_of_frame", "valid_fraction_of_region"])
                            pk = (*pair, region)
                            require(pk not in shared_values or shared_values[pk] == values, "GT residual/valid region differs across methods/conditions")
                            shared_values[pk] = values
                        flow_identity = dict(protocol=protocol["metric_protocol"]["flow"], size=protocol["metric_protocol"]["size_wh"],
                            weight_sha256=identity["raft_weight_sha256"], torch=identity["torch"], torchvision=identity["torchvision"],
                            metric_utils_sha256=identity["metric_utils_sha256"], sequence_id=key[0], previous_token=pair[1], current_token=pair[2],
                            previous_gt_sha256=before["file_sha256"]["gt"], current_gt_sha256=row["file_sha256"]["gt"])
                        require(token == digest(flow_identity), "Flow cache token is not bound to the same GT pair")
                        meta = json.loads((args.flow_cache / f"{token}.json").read_text())
                        require(meta["identity"] == flow_identity, "Flow cache metadata mismatch")
                        hashes.sha(args.flow_cache / f"{token}.npz", meta["npz_sha256"])
                    elif stage == "diagnostics":
                        left, right = method.split("_minus_")
                        require(record["source_output_sha256"] == [predictions[(*key, position, side)]["output_sha256"]
                                for side in [left, right]], "Diagnostic source outputs differ")
                        branch = "perturb" if left == "perturb" else right
                        start, _, d = positions(groups[key], protocol, branch)
                        require(record["lag_from_fork"] == position-start and
                                record["original_perturbed_image_has_left_cache"] == (position >= start+5-d["history_lag"]),
                                "Incorrect perturbation cache-exit position")
                        if method in ["A3_minus_clean", "clean_minus_sham"]:
                            require(record["native_rgb_equal"], "Clean/sham diagnostic equality failed")
        require(flow_complete["unique_pairs"] == len(shard_pairs) and all_receipt["groups"] == len(shard_groups),
                "Shard flow/group receipt coverage mismatch")
        hashes.sha(shard / "all_receipt.json")
    require(len(identities) == 1, "Mixed metric implementations or weights")
    expected = set()
    for key, rows in groups.items():
        for method in METHODS:
            pos = list(range(len(rows))) if method == "input" else ranges[(*key, method)]
            expected.update(("quality", *key, i, method) for i in pos)
            expected.update(("temporal", *key, i, method) for i in pos[1:])
        for left, right in COMPARISONS:
            expected.update(("diagnostics", *key, i, f"{left}_minus_{right}")
                            for i in set(ranges[(*key, left)]) & set(ranges[(*key, right)]))
    require(seen == expected, f"Metric coverage mismatch: missing={len(expected-seen)}, extra={len(seen-expected)}")
    for pair, coverage in flow_coverage.items():
        conditions = {(key[1], key[2]) for key in groups if key[0] == pair[0]}
        require({(step, edit, method) for step, edit in conditions for method in ["input", "A0", "A1", "A2", "A3"]}
                <= coverage, "Missing main-method cross-condition shared GT flow coverage")
    return {"metric_rows": dict(rows_count), "metric_receipts_verified": receipts_count,
            "shared_physical_GT_flow_pairs": len(flow_tokens), "shared_flow_and_GT_residual_verified": True,
            "no_test_quality_used_for_B_decision": True}


def update_checklist(path, result):
    if path is None:
        return
    begin, end = "<!-- LONG_VERIFICATION_STATUS_BEGIN -->", "<!-- LONG_VERIFICATION_STATUS_END -->"
    text = path.read_text()
    if begin in text:
        text = text[:text.index(begin)] + text[text.index(end)+len(end):]
    if result["status"] == "passed":
        inf, met = result["inference"], result["metrics"]
        body = (f"\n## 正式长序列推理与指标最终独立验收\n\n时间：{result['finished_utc']}。"
            f"[验收记录](../audit/long_completion_verification.json)状态为 **passed**。"
            f"全部 {inf['output_hashes_checked']:,} 次预定前向、{inf['complete_branches']} 个分支的真实位置、输出SHA、"
            "RGB8 PNG头、四历史路径/来源/顺序、相同曝光随机种子、restart独立启动、自然事件不断历史及一次DiT均已核验。"
            f"clean/sham与A3共 {inf['clean_sham_vs_A3_bitwise_checks']:,} 次输出SHA相同；"
            f"前四帧组间共 {inf['first_four_pairwise_SHA_checks']} 次SHA核对相同。\n\n"
            f"全部 {met['metric_receipts_verified']} 个指标文件收据与SHA核验通过；实际记录数为 {met['metric_rows']}；"
            f"{met['shared_physical_GT_flow_pairs']} 对真实相邻曝光的GT光流缓存，在各方法、5k/30k及编辑条件间一致，"
            "且GT残差/有效像素记录一致。train域展示与test身份分别核对。此验收不使用test质量打开B，"
            "也不替代长序列v2曲线、视频、逐实例产物及科学结论的各自验收。\n")
    else:
        body = (f"\n## 正式长序列独立验收状态\n\n时间：{result.get('finished_utc', utc())}。状态 **{result['status']}**；"
                f"原因：`{result.get('error', '详见审计状态文件')}`。不得把本次检查记为通过；"
                "详见[audit/long_completion_verification.json](../audit/long_completion_verification.json)。\n")
    temp = path.with_suffix(path.suffix + ".audit.tmp")
    temp.write_text(text.rstrip() + "\n\n" + begin + body + end + "\n")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT/"audit/data_long_v1_frames.jsonl")
    p.add_argument("--protocol", type=Path, default=ROOT/"configs/protocol_v1.json")
    p.add_argument("--predictions", type=Path, default=ROOT/"runs/long_v1")
    p.add_argument("--evaluations", type=Path, default=ROOT/"runs/evaluation_long_v1")
    p.add_argument("--flow-cache", type=Path, default=ROOT/"cache/gt_flow_long_v1")
    p.add_argument("--output", type=Path, default=ROOT/"audit/long_completion_verification.json")
    p.add_argument("--status", type=Path, default=ROOT/"audit/long_completion_verification_status.json")
    p.add_argument("--queue", type=Path, default=ROOT/"runs/A_pipeline_queue_v1.json")
    p.add_argument("--checklist", type=Path)
    p.add_argument("--expect-forward-count", type=int, default=19052)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--inference-only", action="store_true",
                   help="Verify inference provenance without reading or computing evaluation metrics")
    p.add_argument("--poll-seconds", type=float, default=30)
    p.add_argument("--max-wait-hours", type=float, default=24)
    args = p.parse_args()
    if args.inference_only and args.checklist is not None:
        p.error("The legacy delivery checklist requires metric verification; omit --checklist for inference-only")
    protocol = json.loads(args.protocol.read_text())
    groups = load_manifest(args.manifest.resolve())
    planned = Counter()
    for rows in groups.values():
        for branch in BRANCHES:
            start, stop, _ = positions(rows, protocol, branch)
            planned[branch] += stop-start
    require(sum(planned.values()) == args.expect_forward_count, "Plan count mismatch")
    if args.plan:
        print(json.dumps({"groups": len(groups), "planned": dict(planned), "total": sum(planned.values())}))
        return
    args.status.parent.mkdir(parents=True, exist_ok=True)
    with args.status.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started, started_clock = utc(), time.monotonic()
        result = {"started_utc": started, "status": "waiting" if args.wait else "running", "pid": os.getpid(),
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "planned_forward_frames": dict(planned),
                  "manifest": str(args.manifest.resolve()), "protocol_sha256": digest(protocol, True)}
        try:
            def interrupted(signum, _frame):
                raise RuntimeError(f"Verification watcher received signal {signum}")
            signal.signal(signal.SIGTERM, interrupted)
            signal.signal(signal.SIGINT, interrupted)
            while args.wait:
                queue = json.loads(args.queue.read_text())
                states = Counter(j.get("status") for j in queue["jobs"])
                require(not states.get("failed") and queue["status"] not in ["failed", "incomplete"], f"Execution queue failed: {dict(states)}")
                save(args.status, {**result, "heartbeat_utc": utc(), "queue_job_states": dict(states)})
                if queue["status"] == "complete" and all(j["status"] == "complete" and j.get("returncode") == 0 for j in queue["jobs"]):
                    break
                require(time.monotonic()-started_clock < args.max_wait_hours*3600, "Timed out waiting for execution queue")
                time.sleep(max(1, min(60, args.poll_seconds)))
            result.update(status="running", verification_started_utc=utc())
            save(args.status, result)
            hashes = Hashes()
            result["manifest_sha256"] = hashes.sha(args.manifest)
            inference, predictions, ranges = verify_inference(args, protocol, groups, hashes)
            result["inference"] = inference
            if args.inference_only:
                result["metrics"] = {"status": "not_verified_inference_only", "computed_metrics": []}
            else:
                save(args.status, {**result, "stage": "metrics", "heartbeat_utc": utc()})
                result["metrics"] = verify_metrics(args, protocol, groups, predictions, ranges, hashes)
            result.update(status="passed", finished_utc=utc(), unique_files_hashed=len(hashes.values),
                          unique_paths_checked=len(hashes.paths), bytes_hashed=hashes.bytes)
            save(args.output, result)
            save(args.status, result)
            update_checklist(args.checklist, result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        except Exception as error:
            result.update(status="failed", finished_utc=utc(), error=str(error), error_type=type(error).__name__, traceback=traceback.format_exc())
            save(args.output, result)
            save(args.status, result)
            update_checklist(args.checklist, result)
            traceback.print_exc()
            raise SystemExit(1)


if __name__ == "__main__":
    main()
