"""Synthetic end-to-end evaluator test; NOT Harmonizer results.

Uses sixteen artificial 128x128 images and real local LPIPS/RAFT weights on CPU.
The fixture alters only in-process evaluation resolution and registers its own
synthetic protocol. Formal code keeps 1024x576 and twelve RAFT updates.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

import evaluate
import metric_utils
import report_metrics
from history_protocol import canonical_sha


def main():
    root = Path("cache/synthetic_metric_integration").resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.jsonl"
    protocol = {"test_evaluation_authorized": False, "fixture": "synthetic_images_not_Harmonizer_outputs",
                "diagnostics": {"restart_fraction": .5, "perturb_fraction": .3333333333333333,
                                "history_lag": 1, "region_xyxy": [.4, .4, .6, .6],
                                "delta_rgb_8bit": [8, 8, 8], "minimum_followup_frames": 5, "followup_frames": 8}}
    metric_utils.save_json(root / "protocol.json", protocol)
    rows = []
    y, x = np.mgrid[:128, :128]
    base = np.stack(((x * 2) % 256, (y * 2) % 256, ((x + y) % 128) * 2), -1).astype(np.uint8)
    gt = root / "gt.png"
    Image.fromarray(base).save(gt)
    for i in range(16):
        rows.append(dict(sequence_id="synthetic_train", frame_index=i, scene="synthetic_scene", log_token="synthetic_log",
                         camera="SYNTHETIC", sample_data_token=f"synthetic_{i}", timestamp_us=1_000_000+i*100_000,
                         research_split="train", reconstruction_step=5000, edit_mode="none",
                         paths={"input": str(gt), "gt": str(gt), "masks": {}},
                         file_sha256={"input": metric_utils.sha256(gt), "gt": metric_utils.sha256(gt)},
                         gap_before="sequence_start" if i == 0 else "adjacent_sample_data_next", inserted_count=0))
    evaluate.atomic_jsonl(manifest, rows)
    methods = ["input", "A0", "A1", "A2", "A3", "restart", "clean", "sham", "perturb"]
    for branch in methods[1:]:
        start, stop = (8, 16) if branch == "restart" else ((5, 13) if branch in ["clean", "sham", "perturb"] else (0, 16))
        directory = root / "predictions" / branch
        directory.mkdir(parents=True, exist_ok=True)
        header = dict(key=["synthetic_train", 5000, "none"], branch=branch, protocol_sha256=canonical_sha(protocol),
                      manifest_sha256=metric_utils.sha256(manifest), expected_frame_indices=list(range(start, stop)),
                      start_position=start, end_position_exclusive=stop, total_window_frames=16,
                      burn_in=4 if branch in ["A0", "A1", "A2", "A3", "restart"] else 0,
                      diagnostics=protocol["diagnostics"])
        metric_utils.save_json(directory / "run.json", header)
        predictions = []
        for i in range(start, stop):
            a = base.copy()
            if branch == "perturb" and i < 11:
                a[50:78, 50:78] = np.minimum(a[50:78, 50:78].astype(np.int16) + 3, 255).astype(np.uint8)
            target = directory / f"{i:06d}.png"
            Image.fromarray(a).save(target)
            predictions.append({**rows[i], "branch": branch, "output_path": str(target), "output_sha256": metric_utils.sha256(target),
                                "protocol_sha256": canonical_sha(protocol), "feedback_count": 0 if branch == "A0" else max(0, i-(8 if branch=="restart" else 0)-3)})
        evaluate.atomic_jsonl(directory / "predictions.jsonl", predictions)
    # The only smoke reduction is image resolution; all real metric models and
    # their standard settings are retained. Never reuse this fixture's cache.
    evaluate.METRIC_PROTOCOL["version"] = "synthetic_evaluator_integration_smoke_128"
    evaluate.METRIC_PROTOCOL["size_wh"] = [128, 128]
    evaluate.rgb = lambda path, device="cpu": metric_utils.rgb(path, (128, 128), device)
    torch.set_num_threads(2)
    sys.argv = ["evaluate.py", "--manifest", str(manifest), "--protocol", str(root / "protocol.json"),
                "--predictions", str(root / "predictions"), "--output", str(root / "evaluation"),
                "--flow-cache", str(root / "flow"), "--split", "train", "--device", "cpu", "--threads", "2",
                "--methods", *methods]
    evaluate.main()
    receipt = json.loads((root / "evaluation/all_receipt.json").read_text())
    assert receipt["complete_requested_stage"]
    sys.argv = ["report_metrics.py", "--manifest", str(manifest), "--protocol", str(root / "protocol.json"),
                "--evaluations", str(root / "evaluation"), "--output", str(root / "report")]
    report_metrics.main()
    summary = json.loads((root / "report/summary.json").read_text())
    assert summary["complete_metric_and_diagnostic_coverage"]
    assert summary["counts"] == {"quality": 112, "temporal": 103, "diagnostics": 40}
    comparisons = evaluate.jsonl(root / "evaluation/diagnostics/synthetic_train/step5000/none/perturb_minus_clean.jsonl")
    assert any(r["original_perturbed_image_has_left_cache"] and r["difference_regions"]["full"]["output_mae"] > 0 for r in comparisons)
    assert comparisons[-1]["native_rgb_equal"]
    print(json.dumps({"passed": True, "fixture": str(root), "counts": summary["counts"], "plots": len(summary["plots"])}))


if __name__ == "__main__":
    main()
