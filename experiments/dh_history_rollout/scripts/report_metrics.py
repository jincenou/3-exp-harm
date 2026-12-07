#!/usr/bin/env python3
"""Combine verified evaluation shards into paired curves and descriptive tables.

No threshold or protocol is selected from these data. Train demonstrations and
held-out test are always separate. Bootstrap units are acquisition logs, never
individual video frames or cameras. With three test logs, intervals are merely
descriptive and cannot establish a stable population-level ranking.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from metric_utils import digest, save_json, sha256
from history_protocol import canonical_sha, diagnostic_positions


METRICS = ["psnr", "ssim", "lpips", "mae", "lpips_spatial", "gradient_x_mae", "gradient_y_mae"]
TEMPORAL = ["twe_l1", "gt_warp_residual_l1", "residual_change_l1", "valid_fraction_of_frame"]
MAIN = ["input", "A0", "A1", "A2", "A3"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def group_key(r):
    return r["sequence_id"], r["reconstruction_step"], r["edit_mode"]


def observation_key(r):
    return (*group_key(r), r["frame_index"])


def average(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(values)) if values else None


def region_metric(values, metric):
    """Unavailable/empty regions stay missing; zero error remains a valid value.

    A nonempty region with no valid flow pixels has a measured coverage of zero,
    but its image/TWE errors are undefined. Missing masks have neither quantity.
    """
    if values.get("available") is False:
        coverage = metric in {"valid_fraction_of_frame", "valid_fraction_of_region"}
        if not (coverage and values.get("region_pixels", 0) > 0):
            return None
    value = values.get(metric)
    return value if value is not None and math.isfinite(value) else None


def csv_save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def verified_results(roots, manifest_sha, protocol_sha):
    data = {"quality": [], "temporal": [], "diagnostics": []}
    seen, files, metric_identities = set(), [], set()
    for root in roots:
        for p in sorted(root.rglob("*.jsonl")):
            kinds = [s for s in data if s in p.relative_to(root).parts]
            if not kinds:
                continue
            kind = kinds[0]
            receipt_path = p.with_suffix(".receipt.json")
            if not receipt_path.exists():
                raise ValueError(f"Uncommitted metric file: {p}")
            ancestor = p.parent
            while not (ancestor / "identity.json").exists() and ancestor != ancestor.parent:
                ancestor = ancestor.parent
            identity = json.loads((ancestor / "identity.json").read_text())
            receipt = json.loads(receipt_path.read_text())
            if identity["manifest_sha256"] != manifest_sha or identity["protocol_sha256"] != protocol_sha:
                raise ValueError(f"Mixed dataset or protocol in {p}")
            metric_identities.add(digest({k: identity.get(k) for k in ["metric_protocol", "evaluate_sha256", "metric_utils_sha256",
                   "torch", "torchvision", "numpy", "Pillow", "raft_weight_sha256", "vgg_weight_sha256", "lpips_identity"]}))
            if len(metric_identities) != 1:
                raise ValueError("Evaluation shards use different metric implementations or weights")
            if receipt["evaluation_identity_sha256"] != digest(identity) or receipt["sha256"] != sha256(p):
                raise ValueError(f"Metric receipt mismatch: {p}")
            for r in read_jsonl(p):
                key = (kind, *observation_key(r), r.get("method", r.get("comparison")))
                if key in seen:
                    raise ValueError(f"Duplicated metric observation: {key}")
                seen.add(key)
                data[kind].append(r)
            files.append({"path": str(p.resolve()), "sha256": receipt["sha256"]})
    return data, files


def summarize_regions(rows, metric_names):
    groups = defaultdict(list)
    keys = ["research_split", "scene", "log_token", "sequence_id", "reconstruction_step", "edit_mode", "method"]
    for row in rows:
        phases = [row["phase"], "all"] + (["history"] if row["phase"] != "startup" else [])
        for region, values in row["metrics"].items():
            for phase in phases:
                groups[(*tuple(row[k] for k in keys), region, phase)].append(values)
    result = []
    for group, values in sorted(groups.items()):
        r = dict(zip(keys + ["region", "phase"], group))
        r["frames"] = len(values)
        r["available_frames"] = sum(bool(v.get("available")) for v in values)
        for metric in metric_names:
            valid = [region_metric(v, metric) for v in values]
            r[metric] = average(valid)
            r[metric + "_count"] = sum(v is not None for v in valid)
        if "psnr" in metric_names:
            r["psnr_infinite_frames"] = sum(bool(v.get("psnr_is_infinite")) for v in values)
        result.append(r)
    return result


def paired_quality(rows):
    by_exposure = defaultdict(dict)
    for r in rows:
        by_exposure[observation_key(r)][r["method"]] = r
    result = []
    for key, methods in sorted(by_exposure.items()):
        if "A3" not in methods:
            continue
        a = methods["A3"]
        for other in ["A0", "A1", "A2", "restart"]:
            if other not in methods:
                continue
            b = methods[other]
            # A restart has four initial V=1 frames; exclude those from the
            # comparison intended to isolate unequal feedback lengths.
            burn_in_finished = other != "restart" or b.get("feedback_count", 0) > 0
            for region in a["metrics"].keys() & b["metrics"].keys():
                base = {k: a[k] for k in ["research_split", "scene", "log_token", "sequence_id", "reconstruction_step", "edit_mode",
                                           "frame_index", "sample_data_token", "relative_time_s", "phase", "inserted_count"]}
                base.update(comparison=f"A3_minus_{other}", region=region,
                            feedback_count=a["feedback_count"], reference_feedback_count=b["feedback_count"],
                            burn_in_finished=burn_in_finished)
                for m in METRICS:
                    va, vb = region_metric(a["metrics"][region], m), region_metric(b["metrics"][region], m)
                    base[m] = va - vb if va is not None and vb is not None else None
                result.append(base)
    return result


def paired_log_statistics(paired):
    """Average within each log first; bootstrap those log means together."""
    grouped = defaultdict(lambda: defaultdict(list))
    fields = ["research_split", "reconstruction_step", "edit_mode", "comparison", "region"]
    for r in paired:
        if r["phase"] == "startup" or not r["burn_in_finished"]:
            continue
        for phase in ["history", r["phase"]]:
            grouped[(*tuple(r[k] for k in fields), phase)][r["log_token"]].append(r)
    result = []
    rng = np.random.default_rng(42)
    for key, logs in sorted(grouped.items()):
        row = dict(zip(fields + ["phase"], key))
        row["independent_logs"] = len(logs)
        row["independent_logs_definition"] = "logs with paired rows; each metric's effective count is its *_independent_logs"
        row["inference_status"] = "descriptive_small_n" if len(logs) < 10 else "cluster_bootstrap"
        for m in METRICS:
            log_values = [average([r.get(m) for r in samples]) for samples in logs.values()]
            log_values = np.array([v for v in log_values if v is not None], dtype=float)
            row[m + "_independent_logs"] = len(log_values)
            row[m + "_paired_frames"] = sum(r.get(m) is not None and math.isfinite(r[m])
                                             for samples in logs.values() for r in samples)
            row[m + "_inference_status"] = ("no_valid_metric_values" if not len(log_values)
                else "single_log_descriptive_no_interval" if len(log_values) == 1
                else "descriptive_small_n" if len(log_values) < 10 else "cluster_bootstrap")
            row[m] = float(log_values.mean()) if len(log_values) else None
            if len(log_values) >= 2:
                draws = rng.choice(log_values, size=(2000, len(log_values)), replace=True).mean(1)
                row[m + "_low"], row[m + "_high"] = map(float, np.quantile(draws, [.025, .975]))
            else:
                row[m + "_low"] = row[m + "_high"] = None
        result.append(row)
    return result


def diagnostic_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(*group_key(r), r["comparison"])].append(r)
    result = []
    for (seq, step, edit, comparison), samples in sorted(groups.items()):
        samples.sort(key=lambda r: r["frame_index"])
        post = [r for r in samples if r["original_perturbed_image_has_left_cache"]]
        item = dict(sequence_id=seq, reconstruction_step=step, edit_mode=edit, comparison=comparison,
                    research_split=samples[0]["research_split"], scene=samples[0]["scene"], log_token=samples[0]["log_token"],
                    frames=len(samples), frames_after_original_leaves_cache=len(post),
                    all_native_rgb_equal=all(r["native_rgb_equal"] for r in samples),
                    max_output_mae=max(r["difference_regions"]["full"]["output_mae"] for r in samples),
                    post_cache_max_output_mae=max((r["difference_regions"]["full"]["output_mae"] for r in post), default=None),
                    mean_gt_lpips_increment=average([r["gt_metric_increments"]["lpips"] for r in samples]),
                    post_cache_gt_lpips_increment=average([r["gt_metric_increments"]["lpips"] for r in post]))
        item["post_cache_nonidentical_frames"] = sum(not r["native_rgb_equal"] for r in post)
        if len(post) >= 2:
            x = np.array([r["lag_from_fork"] for r in post], dtype=float)
            y = np.array([r["difference_regions"]["full"]["output_mae"] for r in post])
            item["post_cache_mae_slope_per_feedback"] = float(np.polyfit(x, y, 1)[0])
            half = max(1, len(y) // 2)
            item["post_cache_first_half_mae"] = float(y[:half].mean())
            item["post_cache_second_half_mae"] = float(y[-half:].mean())
            # Multiple explicit descriptive thresholds; no outcome-dependent
            # threshold is selected and no finite observation proves permanence.
            for threshold in [0.0, 1e-5, 1 / 255]:
                recovery = next((i for i in range(len(y)) if np.all(y[i:] <= threshold)), None)
                item[f"recovery_lag_mae_le_{threshold:.8g}"] = int(x[recovery]) if recovery is not None else None
            item["recovery_scope"] = "stays below threshold through observed suffix only; right-censored if null"
        result.append(item)
    return result


def plot_curves(quality, paired, diagnostics, output, temporal=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    qgroups, pgroups, dgroups, tgroups = (defaultdict(list) for _ in range(4))
    colors = {"input": "#666666", "A0": "#0072B2", "A1": "#009E73",
              "A2": "#E69F00", "A3": "#CC79A7", "restart": "#D55E00"}
    for r in quality:
        if r["method"] in MAIN:
            qgroups[group_key(r)].append(r)
    for r in paired:
        if r["region"] == "full":
            pgroups[group_key(r)].append(r)
    for r in diagnostics:
        if r["comparison"] in ["perturb_minus_clean", "clean_minus_sham"]:
            dgroups[group_key(r)].append(r)
    for r in temporal:
        if r["method"] in MAIN:
            tgroups[group_key(r)].append(r)
    paths = []
    for group, rows in sorted(qgroups.items()):
        seq, step, edit = group
        directory = output / "curves" / seq / f"step{step}" / edit
        directory.mkdir(parents=True, exist_ok=True)
        base = sorted([r for r in rows if r["method"] == "input"], key=lambda r: r["frame_index"])
        shared_feedback = {r["frame_index"]: r["feedback_count"] for r in rows if r["method"] == "A3"}

        def coordinates(series, axis):
            return [r["relative_time_s"] if axis == "seconds" else
                    shared_feedback.get(r["frame_index"], max(0, r["frame_index"] - 3)) for r in series]

        def annotate_events(axs, axis):
            x = coordinates(base, axis)
            if base:
                axs[-1].step(x, [r["inserted_count"] for r in base], where="post",
                             color="#333333", label="inserted objects", linewidth=.9)
                first_event = True
                for xval, row in zip(x, base):
                    if row.get("events"):
                        for ax in axs:
                            ax.axvline(xval, color="#D55E00", alpha=.18, linewidth=.7,
                                       label="object event" if first_event and ax is axs[-1] else None)
                        first_event = False
            axs[-1].set_ylabel("Object count")
            axs[-1].set_xlabel("Actual elapsed time (s)" if axis == "seconds" else
                               "A3 continuous feedback count (startup shown at 0)")
            for ax in axs:
                ax.grid(alpha=.2)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7, loc="best")

        def save_figure(fig, name):
            fig.suptitle(f"{rows[0]['research_split']} | {seq} | step {step} | {edit}", fontsize=9)
            path = directory / name
            fig.savefig(path, dpi=150)
            plt.close(fig)
            paths.append(str(path))

        for axis in ["seconds", "feedback"]:
            for metric, label, delta_label in [
                ("lpips", "LPIPS (unitless; lower better)", "A3 - reference LPIPS\n(positive: worse)"),
                ("psnr", "PSNR (dB; higher better)", "A3 - reference PSNR (dB)\n(positive: better)"),
                ("ssim", "SSIM (unitless; higher better)", "A3 - reference SSIM\n(positive: better)")]:
                fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
                for method in MAIN:
                    series = sorted([r for r in rows if r["method"] == method], key=lambda r: r["frame_index"])
                    if series:
                        y = [region_metric(r["metrics"]["full"], metric) for r in series]
                        axs[0].plot(coordinates(series, axis), [np.nan if v is None else v for v in y],
                                    color=colors[method], label=method, linewidth=.8)
                for other in ["A0", "A1", "A2", "restart"]:
                    comparison = f"A3_minus_{other}"
                    series = sorted([r for r in pgroups[group] if r["comparison"] == comparison
                                     and r["burn_in_finished"]], key=lambda r: r["frame_index"])
                    if series:
                        axs[1].plot(coordinates(series, axis),
                                    [np.nan if r.get(metric) is None else r[metric] for r in series],
                                    color=colors[other], label=comparison, linewidth=.8)
                axs[0].set_ylabel(label)
                axs[1].set_ylabel(delta_label)
                axs[1].axhline(0, color="black", linewidth=.5)
                annotate_events(axs, axis)
                name = f"quality_{axis}.png" if metric == "lpips" else f"quality_{metric}_{axis}.png"
                save_figure(fig, name)
            if tgroups[group]:
                fig, axs = plt.subplots(5, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
                for method in MAIN:
                    series = sorted([r for r in tgroups[group] if r["method"] == method], key=lambda r: r["frame_index"])
                    for ax, metric in [(axs[0], "twe_l1"), (axs[1], "residual_change_l1")]:
                        if series:
                            y = [region_metric(r["metrics"]["full"], metric) for r in series]
                            ax.plot(coordinates(series, axis), [np.nan if v is None else v for v in y],
                                    color=colors[method], label=method, linewidth=.8)
                # Flow and its validity are shared for all methods. Plot that
                # reference once, rather than implying five independent flows.
                reference = sorted([r for r in tgroups[group] if r["method"] == "input"], key=lambda r: r["frame_index"])
                for ax, metric, label in [(axs[2], "gt_warp_residual_l1", "shared GT warp residual"),
                                          (axs[3], "valid_fraction_of_frame", "shared GT valid fraction")]:
                    values = [region_metric(r["metrics"]["full"], metric) for r in reference]
                    ax.plot(coordinates(reference, axis), [np.nan if v is None else v for v in values],
                            color="#333333", label=label, linewidth=.9)
                axs[0].set_ylabel("TWE (RGB L1 [0,1])")
                axs[1].set_ylabel("Residual change\n(RGB L1 [0,1])")
                axs[2].set_ylabel("GT warp residual\n(RGB L1 [0,1])")
                axs[3].set_ylabel("Valid / frame pixels")
                axs[3].set_ylim(-.02, 1.02)
                annotate_events(axs, axis)
                save_figure(fig, f"temporal_{axis}.png")
        if dgroups[group]:
            fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
            for comparison in ["perturb_minus_clean", "clean_minus_sham"]:
                series = sorted([r for r in dgroups[group] if r["comparison"] == comparison], key=lambda r: r["frame_index"])
                for region in ["full", "perturb_box_fixed_image_coordinates", "outside_perturb_box"]:
                    axs[0].plot([r["lag_from_fork"] for r in series], [r["difference_regions"][region]["output_mae"] for r in series], label=f"{comparison}/{region}", linewidth=.8)
                axs[1].plot([r["lag_from_fork"] for r in series], [r["gt_metric_increments"]["lpips"] for r in series], label=comparison)
                exited = [r["lag_from_fork"] for r in series if r["original_perturbed_image_has_left_cache"]]
                if exited:
                    for ax in axs:
                        ax.axvline(min(exited), color="black", linestyle="--", linewidth=.6)
            axs[0].set_ylabel("Output mean RGB difference")
            axs[1].set_ylabel("GT LPIPS error increment")
            axs[1].set_xlabel("Feedback steps since perturbation fork; dashed: original leaves queue")
            for ax in axs:
                ax.grid(alpha=.2); ax.legend(fontsize=6)
            path = directory / "perturbation.png"
            fig.savefig(path, dpi=150); plt.close(fig); paths.append(str(path))
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--evaluations", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test", "train"], action="append")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    protocol = json.loads(args.protocol.read_text())
    manifest = read_jsonl(args.manifest)
    manifest_sha, protocol_sha = sha256(args.manifest), canonical_sha(protocol)
    data, files = verified_results(args.evaluations, manifest_sha, protocol_sha)
    if args.split:
        manifest = [r for r in manifest if r["research_split"] in args.split]
        data = {k: [r for r in rows if r["research_split"] in args.split] for k, rows in data.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for r in manifest:
        groups[group_key(r)].append(r)
    missing = []
    for stage in ["quality", "temporal"]:
        present = {(*observation_key(r), r["method"]) for r in data[stage]}
        for group, rows in groups.items():
            rows.sort(key=lambda r: r["frame_index"])
            for method in MAIN:
                expected = rows if stage == "quality" else rows[1:]
                absent = [r["frame_index"] for r in expected if (*observation_key(r), method) not in present]
                if absent:
                    missing.append({"stage": stage, "group": list(group), "method": method, "missing_frame_indices": absent})
    diagnostic_present = defaultdict(lambda: defaultdict(set))
    for r in data["diagnostics"]:
        diagnostic_present[group_key(r)][r["comparison"]].add(r["frame_index"])
    for group, rows in groups.items():
        try:
            restart, fork, parameters = diagnostic_positions(rows, protocol)
        except ValueError as e:
            missing.append({"stage": "diagnostics", "group": list(group), "reason": str(e)})
            continue
        stop = min(len(rows), fork + parameters.get("followup_frames", len(rows)))
        for comparison in ["A3_minus_restart", "A3_minus_clean", "clean_minus_sham", "perturb_minus_clean", "perturb_minus_sham"]:
            required = rows[restart:] if comparison == "A3_minus_restart" else rows[fork:stop]
            absent = [r["frame_index"] for r in required if r["frame_index"] not in diagnostic_present[group][comparison]]
            if absent:
                missing.append({"stage": "diagnostics", "group": list(group), "comparison": comparison, "missing_frame_indices": absent})
    quality_summary = summarize_regions(data["quality"], METRICS)
    temporal_summary = summarize_regions(data["temporal"], TEMPORAL)
    paired = paired_quality(data["quality"])
    stats = paired_log_statistics(paired)
    diag = diagnostic_summary(data["diagnostics"])
    csv_save(args.output / "quality_by_scene_region_phase.csv", quality_summary)
    csv_save(args.output / "temporal_by_scene_region_phase.csv", temporal_summary)
    csv_save(args.output / "paired_per_frame.csv", paired)
    csv_save(args.output / "paired_log_bootstrap.csv", stats)
    csv_save(args.output / "diagnostic_summary.csv", diag)
    plots = [] if args.no_plots else plot_curves(data["quality"], paired, data["diagnostics"], args.output, data["temporal"])
    equality_failures = [r for r in diag if r["comparison"] in ["A3_minus_clean", "clean_minus_sham"] and not r["all_native_rgb_equal"]]
    val_logs = {r["log_token"] for r in manifest if r["research_split"] == "val"}
    report = {"manifest_sha256": manifest_sha, "protocol_sha256": protocol_sha,
              "report_script_sha256": sha256(__file__), "source_files": files,
              "counts": {k: len(v) for k, v in data.items()}, "groups": len(groups),
              "independent_logs_by_split": {s: len({r["log_token"] for r in manifest if r["research_split"] == s}) for s in ["train", "val", "test"]},
              "missing": missing, "clean_or_sham_equality_failures": equality_failures,
              "complete_metric_and_diagnostic_coverage": not missing and not equality_failures,
              "plots": plots, "B_gate": "insufficient_validation_evidence" if not val_logs else "requires_separate_review_of_validation_diagnostics_and_initialization",
              "self_rollout_benefit": "unverified", "FVD": {"value": None, "reason": "insufficient_independent_videos"},
              "interpretation": ["History quality effects, propagation and cumulative worsening are distinct claims.",
                  "Propagation after the perturbed source leaves four-frame cache is not by itself worsening relative to GT.",
                  "Train-domain scene-1081 is reported separately from test; no test result opens the B training gate.",
                  "Static background and true dynamic-object masks are unavailable; proxy regions are labelled.",
                  "Each paired metric reports its own effective independent-log count; missing/empty masks are not zero errors.",
                  "Log-cluster intervals with three test logs are descriptive; no frame-level independence is assumed."]}
    save_json(args.output / "summary.json", report)
    print(json.dumps({"counts": report["counts"], "missing_groups_or_methods": len(missing),
                      "complete": report["complete_metric_and_diagnostic_coverage"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
