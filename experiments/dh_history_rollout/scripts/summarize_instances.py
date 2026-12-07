#!/usr/bin/env python3
"""Validate complete instance JSONL/CSV coverage and write a descriptive report."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_SHA = "eac88dc833f55d87326f177c0d4696b6d31e8b9c0fea18e7e497df0214c08a26"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def average(values):
    return sum(values) / len(values) if values else None


def read_jsonl(path):
    with Path(path).open() as handle:
        for line in handle:
            yield json.loads(line)


def metrics(row, baseline=False):
    comparison = row["comparisons"]["input_minus_gt" if baseline else "output_minus_gt"]
    return {"mean_color_L1_to_GT": comparison["mean_rgb_delta_l1"],
            "abs_texture_Sobel_delta_to_GT": abs(comparison["texture_sobel_delta"]),
            "boundary_gradient_MAE_to_GT": comparison["boundary_gradient_mae"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT / "reports/instances_v1")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/实例区域诊断结果.md")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    inventory = json.loads((ROOT / "audit/instance_source_inventory.json").read_text())
    manifest = list(read_jsonl(ROOT / "audit/data_long_v1_frames.jsonl"))
    source = {(r["sequence_id"], r["frame_index"], r["reconstruction_step"]): r for r in manifest if r["edit_mode"] == "multi"}
    visibility_audit = json.loads((ROOT / "audit/instance_visibility_expectations.json").read_text())
    if visibility_audit["status"] != "passed":
        raise ValueError("Independent saved-alpha visibility audit failed")
    expected_visibility = {(item["sequence_id"],item["frame_index"],item["stage"],item["instance_token"]):
                           item["source_visible_pixels_quantized"] for item in visibility_audit["checks"]}
    audits = []
    per_scene = defaultdict(lambda: defaultdict(list))
    per_instance = defaultdict(lambda: defaultdict(list))
    instance_counts = defaultdict(lambda: defaultdict(int))
    pending = []
    for sequence in inventory["sequences"]:
        seq = sequence["sequence_id"]
        directory = args.results_root / seq
        summary_path = directory / "summary.json"
        if not summary_path.exists():
            pending.append(seq)
            continue
        summary = json.loads(summary_path.read_text())
        if summary["status"] != "complete" or summary["config_sha256"] != CONFIG_SHA:
            raise ValueError(f"Incomplete or changed analysis: {seq}")
        tokens = {item["instance_token"] for item in sequence["instance_inventory"]}
        expected = {(frame, stage, token, branch) for frame in range(sequence["frames"])
                    for stage in (5000, 30000) for token in tokens for branch in ("A0", "A1", "A2", "A3")}
        seen = set()
        areas = {}
        na_count = 0
        event_keys = set()
        total_event_rows = 0
        previous = {}
        for row in read_jsonl(directory / "instances.jsonl"):
            key = (row["frame_index"], row["reconstruction_step"], row["instance_token"], row["branch"])
            if key in seen or key not in expected or row["sequence_id"] != seq:
                raise ValueError(f"Duplicate or foreign instance record: {seq}/{key}")
            seen.add(key)
            if row["analysis_config_sha256"] != CONFIG_SHA:
                raise ValueError("Changed instance protocol")
            origin = source[(seq, row["frame_index"], row["reconstruction_step"])]
            if (row["sample_data_token"], row["timestamp_us"]) != (origin["sample_data_token"], origin["timestamp_us"]):
                raise ValueError("Wrong exposure identity")
            expected_events = [event for event in origin.get("events", []) if event.get("instance_token") == row["instance_token"]]
            if row["events"] != expected_events:
                raise ValueError("Lost or changed instance event")
            if row["active_in_condition"] != (row["instance_token"] in origin["active_instance_tokens"]):
                raise ValueError("Wrong active state")
            native_pixels = expected_visibility[(seq,row["frame_index"],row["reconstruction_step"],row["instance_token"])]
            if row["native_visible_pixels_from_saved_alpha"] != native_pixels:
                raise ValueError("Reported visibility differs from independent alpha histogram")
            if (row["condition_visible_pixels_eval"] > 0) != (native_pixels > 0):
                raise ValueError("Mask resizing lost or invented visible support")
            if expected_events:
                total_event_rows += 1
                event_keys.add(key[:3])
            area_key = (row["frame_index"], row["instance_token"])
            area = (row["common_visible_pixels_eval"], row["common_boundary_pixels_eval"])
            if area_key in areas and areas[area_key] != area:
                raise ValueError("Stages or methods use different common regions")
            areas[area_key] = area
            inst_key = (sequence["scene"], row["reconstruction_step"], row["instance_token"], row["branch"])
            instance_counts[inst_key]["records"] += 1
            instance_counts[inst_key]["event_records"] += int(bool(expected_events))
            prior_key = (row["reconstruction_step"], row["instance_token"], row["branch"])
            prior = previous.get(prior_key)
            valid_pair = prior is not None and prior["frame_index"] == row["frame_index"] - 1 and prior["status"] == row["status"] == "measured"
            if not valid_pair and any(value is not None for fields in row["temporal_delta"].values() for value in fields.values()):
                raise ValueError("Temporal differences bridge zero visibility or a missing frame")
            previous[prior_key] = row
            if row["condition_visible_pixels_eval"] == 0:
                na_count += 1
                instance_counts[inst_key]["zero_visible_records"] += 1
                if row["status"] != "N/A_zero_condition_visibility" or any(value is not None for fields in row["features"].values() for value in fields.values()):
                    raise ValueError("Zero-visible frame has non-null metrics")
                if any(value is not None for fields in row["comparisons"].values() for value in fields.values()):
                    raise ValueError("Zero-visible frame has non-null comparison")
                continue
            if row["status"] != "measured":
                raise ValueError("Visible frame was not measured")
            instance_counts[inst_key]["visible_records"] += 1
            if row["frame_index"] < 4:
                instance_counts[inst_key]["burnin_visible_records"] += 1
                continue
            instance_counts[inst_key]["primary_visible_records"] += 1
            for field, value in metrics(row).items():
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Nonfinite or negative absolute metric")
                per_scene[(sequence["scene"], row["reconstruction_step"], row["branch"])][field].append(value)
                per_instance[inst_key][field].append(value)
            if row["branch"] == "A0":
                for field, value in metrics(row, baseline=True).items():
                    per_scene[(sequence["scene"], row["reconstruction_step"], "input")][field].append(value)
        if seen != expected:
            raise ValueError(f"Missing {len(expected-seen)} instance records: {seq}")
        csv_seen = set()
        with (directory / "instances.csv").open() as handle:
            for row in csv.DictReader(handle):
                key = (int(row["frame_index"]), int(row["reconstruction_step"]), row["instance_token"], row["branch"])
                if key in csv_seen:
                    raise ValueError("Duplicate CSV row")
                csv_seen.add(key)
                if int(row["condition_visible_pixels_eval"]) == 0 and row["features.output.mean_rgb.r"] != "":
                    raise ValueError("CSV N/A was not empty")
        if csv_seen != expected:
            raise ValueError("CSV/JSONL coverage differs")
        audits.append({"sequence_id": seq, "scene": sequence["scene"], "research_split": sequence["research_split"],
            "frames": sequence["frames"], "instances": sequence["instances"], "expected_rows": len(expected),
            "jsonl_rows": len(seen), "csv_rows": len(csv_seen), "zero_visible_rows": na_count,
            "unique_stage_frame_instance_event_records": len(event_keys), "event_rows_across_methods": total_event_rows,
            "all_common_regions_identical_across_stages_and_methods": True,
            "zero_visibility_metrics_null": True, "events_match_manifest": True,
            "visibility_matches_independent_saved_alpha_histograms": True,
            "jsonl_sha256": sha(directory / "instances.jsonl"), "csv_sha256": sha(directory / "instances.csv")})
    if pending and not args.allow_partial:
        raise ValueError(f"Instance results not complete for {pending}")
    if not audits:
        raise ValueError("No complete instance results to summarize")
    args.results_root.mkdir(parents=True, exist_ok=True)
    audit = {"status": "partial" if pending else "passed", "config_sha256": CONFIG_SHA,
             "reported_metric_means_scope":"fifth_frame_onwards; first_four_retained_in_per_frame_files_and_counted_separately",
             "independent_visibility_audit_sha256":sha(ROOT / "audit/instance_visibility_expectations.json"),
             "sequences": audits, "pending_sequences": pending,
             "total_rows": sum(item["jsonl_rows"] for item in audits),
             "total_zero_visible_rows": sum(item["zero_visible_rows"] for item in audits)}
    (args.results_root / "verification.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False)+"\n")
    instance_table = []
    for key, counts in sorted(instance_counts.items()):
        instance_table.append({"scene":key[0], "stage":key[1], "instance_token":key[2], "branch":key[3],
            **{name:counts.get(name,0) for name in ("records","visible_records","burnin_visible_records","primary_visible_records","zero_visible_records","event_records")},
            **{name:average(per_instance[key].get(name,[])) for name in ("mean_color_L1_to_GT","abs_texture_Sobel_delta_to_GT","boundary_gradient_MAE_to_GT")}})
    with (args.results_root / "instance_summary.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(instance_table[0]))
        writer.writeheader();writer.writerows(instance_table)
    lines = ["# 实例区域诊断结果", "", f"状态：{'阶段性结果，部分序列尚未完成' if pending else '四段序列的逐实例诊断与覆盖验收完成'}。本分析使用预注册定义，配置 SHA-256 为 `{CONFIG_SHA}`。", "",
        "本结果描述 A 的修复输出。test 场景仅用于固定协议评价，不用于启动 B 或选择训练设置；scene-1081 为训练域夜间展示。资产与实拍 GT 外观不保证逐像素一致，GT 差值下降不能单独解释为资产身份保持改善。", "",
        "## 覆盖与零可见帧", "", "| 场景 | 研究划分 | 曝光 | instance | JSONL/CSV 行数 | 零可见 N/A 行数 | 去重事件帧 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in audits:
        lines.append(f"| {item['scene']} | {item['research_split']} | {item['frames']} | {item['instances']} | {item['jsonl_rows']} | {item['zero_visible_rows']} | {item['unique_stage_frame_instance_event_records']} |")
    lines += ["", "每行是一帧×重建阶段×instance×方法；N/A 行数包含四种 A 方法，事件记录数按阶段×曝光×instance 去重。所有预期组合均在 JSONL/CSV 中一一对应；对象零可见时指标为空，邻帧差分不会跨过零可见帧。可见性逐项对照独立解码的原始 alpha 直方图，事件与原 manifest 完全一致。", "",
        "## 描述性代理指标", "", "下表从第五帧起，在各场景及重建阶段内对所有可见 instance–曝光等权平均。前四帧无历史启动记录保留在逐帧文件中，并在逐实例聚合表单列其可见数量。颜色列为区域均值 RGB 相对 GT 的 L1 差；纹理列为区域 Sobel 幅值均值相对 GT 的绝对差；边界列为共同 mask 边界带内梯度幅值相对 GT 的 MAE。它们描述差异，不是独立质量排名。", "",
        "| 场景 | 重建步数 | 方法 | 均值颜色差 | 纹理代理差 | 边界梯度差 |", "| --- | ---: | --- | ---: | ---: | ---: |"]
    for item in audits:
        for stage in (5000,30000):
            for branch in ("input","A0","A1","A2","A3"):
                vals=per_scene[(item["scene"],stage,branch)]
                means=[average(vals.get(field,[])) for field in ("mean_color_L1_to_GT","abs_texture_Sobel_delta_to_GT","boundary_gradient_MAE_to_GT")]
                lines.append("| "+item["scene"]+" | "+str(stage)+" | "+branch+" | "+" | ".join(f"{x:.6f}" if x is not None else "N/A" for x in means)+" |")
    lines += ["", "5k/30k 对同一 instance 和曝光使用共同可见支持并集，所有方法共享同一边界带。边界来自渲染资产支持，不是 GT 语义轮廓；Sobel 受对比度、纹理与模糊共同影响。时间差分未补偿相机与物体运动，应与共享 GT 光流的 TWE、事件及并排视频共同判断，不将代理指标变化直接称为错误累积。", "",
        "## 可追溯结果", "", "- [逐实例聚合表](instances_v1/instance_summary.csv)：每个 instance、阶段、方法的可见/N/A/事件数量及指标均值。", "- [覆盖与内容验收](instances_v1/verification.json)：JSONL/CSV SHA、逐组合完整性、事件与零可见规则验证。", "- [预注册定义与字段](实例诊断定义与字段.md)：颜色、纹理、边界、邻帧差分及事件邻域的准确口径。"]
    for item in audits:
        seq=item["sequence_id"]
        lines.append(f"- {item['scene']}：[逐帧 JSONL](instances_v1/{seq}/instances.jsonl)；[CSV](instances_v1/{seq}/instances.csv)；[运行回执](instances_v1/{seq}/summary.json)。")
    args.report.write_text("\n".join(lines)+"\n")
    print(json.dumps({"status":audit["status"],"sequences":len(audits),"rows":audit["total_rows"],"report":str(args.report)}))


if __name__ == "__main__":
    main()
