#!/usr/bin/env python3
"""Evaluate A0--A3 and causal diagnostic branches on an immutable manifest.

Substages: flow (GT only), quality, temporal, or all. Prediction files are the
runner's per-branch predictions.jsonl. No result is inferred from a filename
without its recorded identity and SHA. Evaluation is separate from inference.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import importlib.metadata
import json
import math
from pathlib import Path
import sys

import numpy as np
import PIL
from PIL import Image
import torch
import torchvision

from metric_utils import (digest, dilate, fb_mask, mask_support, quality_metrics,
                          rgb, save_json, sha256, temporal_metrics)
from history_protocol import canonical_sha


METRIC_PROTOCOL = {
    "version": "dh_history_metrics_v1",
    "size_wh": [1024, 576], "images": "PIL RGB uint8 to float32 [0,1], BILINEAR resize, no crop",
    "psnr": "-10 log10(mean squared RGB error), data_range=1; exact equality has null psnr and psnr_is_infinite=true",
    "ssim": "RGB channel mean, Gaussian 11x11 sigma1.5, population covariance, K1=.01 K2=.03; valid window centers only",
    "lpips": "lpips VGG v0.1 calibrated; standard spatial=False scalar; inputs [-1,1]; no clipping of metric",
    "lpips_spatial": "same forward, calibrated layer responses bilinearly upsampled align_corners=False and summed; regional mean has contextual receptive fields",
    "flow": {"model": "torchvision raft_large C_T_SKHT_V2", "updates": 12, "precision": "float32",
             "input": "same resized GT RGB, affine [0,1] to [-1,1]", "directions": "both, sequential",
             "fb_alpha": .01, "fb_beta": .5, "cache_dtype": "float32",
             "valid": "sampled backward coordinates in closed image bounds AND ||b+sample(f,b)||^2 <= .5+.01*(||b||^2+||sample(f,b)||^2)",
             "warp": "previous image sampled using current-to-previous GT flow; bilinear align_corners=True",
             "twe": "valid-pixel mean of mean-channel abs(current_prediction - warped_previous_prediction)",
             "gt_residual": "same expression for GT; residual_change is L1 of prediction temporal residual minus GT temporal residual"},
    "regions": {"support": "nonzero source mask -> BOX resize -> >0; union over all reconstruction stages of same physical frame, multi edit",
                "edit_boundary_radius": 8, "background_exclusion_radius": 16,
                "outside_edit_actor_proxy": "complement of dilated union(edit_support,native_actor_alpha,unoccluded_asset_alpha,alpha); NOT validated static background",
                "native_actor_proxy": "Gaussian ownership contribution, not GT dynamic-object semantic mask",
                "static_background": "N/A unless reliable semantic masks are supplied",
                "dynamic_original_objects": "N/A unless reliable semantic masks are supplied",
                "temporal_regions": "current-frame region intersected with shared GT forward-backward validity"},
}


def jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def condition_key(r):
    return (r["sequence_id"], int(r["reconstruction_step"]), r["edit_mode"])


def frame_key(r):
    return (*condition_key(r), int(r["frame_index"]))


class Sources:
    def __init__(self, manifest):
        self.manifest = manifest.resolve()
        self.root = self.manifest.parent
        self.rows = jsonl(manifest)
        self.by_frame, self.groups, self.exposures = {}, defaultdict(list), defaultdict(list)
        self.checked = {}
        for r in self.rows:
            key = frame_key(r)
            if key in self.by_frame:
                raise ValueError(f"Duplicate manifest key {key}")
            self.by_frame[key] = r
            self.groups[condition_key(r)].append(r)
            self.exposures[(r["sequence_id"], int(r["frame_index"]))].append(r)
        for k, rows in self.groups.items():
            rows.sort(key=lambda x: x["frame_index"])
            for a, b in zip(rows, rows[1:]):
                if b["frame_index"] != a["frame_index"] + 1 or b["timestamp_us"] <= a["timestamp_us"]:
                    raise ValueError(f"Non-contiguous physical sequence {k}")
                if a["scene"] != b["scene"] or a["camera"] != b["camera"]:
                    raise ValueError(f"Mixed sequence identity {k}")
        for rows in self.exposures.values():
            if len({(r["sample_data_token"], r["timestamp_us"], r["research_split"]) for r in rows}) != 1:
                raise ValueError("Condition identity mismatch for same physical frame")

    def path(self, r, role, mask=None):
        value = r["paths"][role] if mask is None else r["paths"]["masks"][mask]
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def checked_path(self, r, role, mask=None):
        p = self.path(r, role, mask)
        expected = r.get("file_sha256", {}).get(role) if mask is None else r.get("file_sha256", {}).get("masks", {}).get(mask)
        if p not in self.checked:
            self.checked[p] = sha256(p)
        if expected and expected != self.checked[p]:
            raise ValueError(f"Source SHA mismatch: {p}")
        return p

    def gt_sha(self, r):
        p = self.checked_path(r, "gt")
        return self.checked[p]

    def regions(self, r, device):
        h, w = METRIC_PROTOCOL["size_wh"][::-1]
        full = torch.ones(h, w, device=device, dtype=torch.bool)
        related = [x for x in self.exposures[(r["sequence_id"], r["frame_index"])] if x["edit_mode"] == "multi"]
        result = {"full": full, "static_background": None, "dynamic_original_objects": None}
        if not related:
            # Existing adapted val rows may not contain the complete multi-condition masks.
            return {**result, "edit_support_union": None, "visible_asset_union": None,
                    "native_actor_proxy_union": None, "edit_boundary": None, "outside_edit_actor_proxy": None}
        unions = {}
        for role in ["edit_support", "alpha", "native_actor_alpha", "unoccluded_asset_alpha"]:
            union = torch.zeros_like(full)
            for x in related:
                if role not in x["paths"].get("masks", {}):
                    union = None
                    break
                union |= mask_support(self.checked_path(x, "masks", role), device=device)
            unions[role] = union
        support = unions["edit_support"]
        boundary = None if support is None else dilate(support, 8) & dilate(~support, 8)
        proxy = None if any(x is None for x in unions.values()) else ~dilate(
            unions["edit_support"] | unions["alpha"] | unions["native_actor_alpha"] | unions["unoccluded_asset_alpha"], 16)
        result.update(edit_support_union=support, visible_asset_union=unions["alpha"],
                      native_actor_proxy_union=unions["native_actor_alpha"], edit_boundary=boundary,
                      outside_edit_actor_proxy=proxy)
        for token in sorted({t for x in related for t in x.get("active_instance_tokens", [])}):
            role = f"instance_{token}_alpha"
            masks = [mask_support(self.checked_path(x, "masks", role), device=device)
                     for x in related if role in x["paths"].get("masks", {})]
            if masks:
                result[f"instance_{token}"] = torch.stack(masks).any(0)
        return result


class Predictions:
    def __init__(self, root, source, protocol_sha):
        self.rows = {}
        self.expected = {}
        self.headers = {}
        if root is None:
            return
        for log in sorted(root.rglob("predictions.jsonl")):
            header_path = log.parent / "run.json"
            if not header_path.exists():
                raise ValueError(f"Prediction journal lacks run identity: {log}")
            header = json.loads(header_path.read_text())
            if header["manifest_sha256"] != sha256(source.manifest):
                continue
            if header["protocol_sha256"] != protocol_sha:
                raise ValueError(f"Run protocol mismatch: {header_path}")
            branch_key = (*tuple(header["key"]), header["branch"])
            if branch_key in self.expected:
                raise ValueError(f"Multiple run directories for the same branch: {branch_key}")
            self.expected[branch_key] = header["expected_frame_indices"]
            self.headers[branch_key] = header
            for r in jsonl(log):
                key = (*frame_key(r), r["branch"])
                if key in self.rows:
                    raise ValueError(f"Duplicate prediction identity: {key}")
                base = source.by_frame.get(frame_key(r))
                if base is None:
                    continue  # A root can hold runs for multiple immutable manifests.
                for field in ["sample_data_token", "timestamp_us"]:
                    if field in r and r[field] != base[field]:
                        raise ValueError(f"Prediction exposure mismatch: {key} {field}")
                recorded_protocol = r.get("protocol_sha256", r.get("protocol_sha"))
                if recorded_protocol != protocol_sha:
                    raise ValueError(f"Prediction protocol mismatch: {log}")
                p = Path(r["output_path"])
                if not p.is_absolute():
                    p = log.parent / p
                expected = r.get("output_sha256", r.get("sha256"))
                if expected is None:
                    raise ValueError(f"Prediction missing output SHA: {log}")
                if sha256(p) != expected:
                    raise ValueError(f"Prediction output SHA mismatch: {p}")
                self.rows[key] = {**r, "output_path": str(p), "output_sha256": expected}

    def get(self, r, method):
        return self.rows.get((*frame_key(r), method))


class FlowCache:
    def __init__(self, root, source, weight, device):
        self.root, self.source, self.weight, self.device = root, source, weight, device
        self.model = None
        self.identity = dict(protocol=METRIC_PROTOCOL["flow"], size=METRIC_PROTOCOL["size_wh"],
                             weight_sha256=sha256(weight), torch=torch.__version__, torchvision=torchvision.__version__,
                             metric_utils_sha256=sha256(Path(__file__).with_name("metric_utils.py")))

    def pair(self, before, after, create=True):
        if before["sequence_id"] != after["sequence_id"] or after["frame_index"] != before["frame_index"] + 1:
            raise ValueError("Flow pair is not physically adjacent")
        identity = dict(**self.identity, sequence_id=after["sequence_id"], previous_token=before["sample_data_token"],
                        current_token=after["sample_data_token"], previous_gt_sha256=self.source.gt_sha(before),
                        current_gt_sha256=self.source.gt_sha(after))
        token = digest(identity)
        path, meta = self.root / f"{token}.npz", self.root / f"{token}.json"
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / f"{token}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._pair_locked(before, after, create, identity, token, path, meta)

    def _pair_locked(self, before, after, create, identity, token, path, meta):
        if meta.exists():
            saved = json.loads(meta.read_text())
            if saved["identity"] != identity or saved["npz_sha256"] != sha256(path):
                raise ValueError(f"Corrupt flow cache: {meta}")
        else:
            if not create:
                raise FileNotFoundError(f"Run --stage flow first: missing {meta}")
            if self.model is None:
                from torchvision.models.optical_flow import raft_large
                self.model = raft_large(weights=None, progress=False)
                self.model.load_state_dict(torch.load(self.weight, map_location="cpu", weights_only=True), strict=True)
                self.model.eval().requires_grad_(False).to(self.device)
            a = rgb(self.source.checked_path(before, "gt"), device=self.device) * 2 - 1
            b = rgb(self.source.checked_path(after, "gt"), device=self.device) * 2 - 1
            with torch.inference_mode():
                forward = self.model(a, b, num_flow_updates=12)[-1]
                backward = self.model(b, a, num_flow_updates=12)[-1]
                valid = fb_mask(forward, backward)
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, forward=forward.cpu().numpy(), backward=backward.cpu().numpy(), valid=valid.cpu().numpy())
            tmp.replace(path)
            saved = dict(identity=identity, npz_sha256=sha256(path), valid_fraction=float(valid.float().mean()))
            save_json(meta, saved)
        with np.load(path, allow_pickle=False) as v:
            backward = torch.from_numpy(v["backward"]).to(self.device)
            valid = torch.from_numpy(v["valid"]).to(self.device)
        return backward, valid, token


def build_lpips(vgg_path, device):
    """Load VGG from an explicit file, avoiding torchvision download fallback."""
    import lpips
    model = lpips.LPIPS(net="vgg", version="0.1", pnet_rand=True, pretrained=True, spatial=False, verbose=False)
    state = torch.load(vgg_path, map_location="cpu", weights_only=True)
    for name in ["slice1", "slice2", "slice3", "slice4", "slice5"]:
        module = getattr(model.net, name)
        remap = {k: state["features." + k] for k in module.state_dict()}
        module.load_state_dict(remap, strict=True)
    model.eval().requires_grad_(False).to(device)
    calibration = Path(lpips.__file__).parent / "weights/v0.1/vgg.pth"
    return model, {"package": importlib.metadata.version("lpips"), "vgg_sha256": sha256(vgg_path),
                   "calibration_sha256": sha256(calibration), "source_sha256": sha256(Path(lpips.__file__).parent / "lpips.py")}


def lpips_metadata(vgg_path):
    import lpips
    package = Path(lpips.__file__).parent
    return {"package": importlib.metadata.version("lpips"), "vgg_sha256": sha256(vgg_path),
            "calibration_sha256": sha256(package / "weights/v0.1/vgg.pth"), "source_sha256": sha256(package / "lpips.py")}


def atomic_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def output_file(root, stage, group, method):
    seq, step, edit = group
    return root / stage / seq / f"step{step}" / edit / f"{method}.jsonl"


def frame_metadata(r, all_rows, prediction=None):
    pos = next(i for i, x in enumerate(all_rows) if x["frame_index"] == r["frame_index"])
    n = len(all_rows)
    entry = {k: r[k] for k in ["sequence_id", "frame_index", "scene", "log_token", "camera", "sample_data_token",
                                "timestamp_us", "research_split", "reconstruction_step", "edit_mode"]}
    entry.update(relative_time_s=(r["timestamp_us"] - all_rows[0]["timestamp_us"]) / 1e6,
                 feedback_count=max(0, pos - 3), phase="startup" if pos < 4 else ["early", "middle", "late"][min(2, (pos - 4) * 3 // max(1, n - 4))],
                 inserted_count=r.get("inserted_count", len(r.get("active_instance_tokens", []))),
                 active_instance_tokens=r.get("active_instance_tokens", []), events=r.get("events", []),
                 source_frame_events=r.get("source_frame_events", []))
    if prediction:
        entry["feedback_count"] = prediction.get("feedback_count", entry["feedback_count"])
        entry["prediction_identity"] = {k: prediction.get(k) for k in ["output_sha256", "protocol_sha256", "seed", "branch"]}
    return entry


def validate_completed(path, identity_sha, expected_keys):
    meta = path.with_suffix(".receipt.json")
    if not meta.exists():
        return False
    saved = json.loads(meta.read_text())
    if saved["evaluation_identity_sha256"] != identity_sha or saved["keys"] != expected_keys or saved["sha256"] != sha256(path):
        raise ValueError(f"Existing evaluation does not match current job: {path}")
    return True


def write_result(path, rows, identity_sha, keys):
    atomic_jsonl(path, rows)
    save_json(path.with_suffix(".receipt.json"), {"evaluation_identity_sha256": identity_sha, "keys": keys,
                                                "sha256": sha256(path), "rows": len(rows)})


def diagnose_group(sources, predictions, group, rows, args, identity_sha):
    """Same-exposure branch differences, separate from differences versus GT."""
    comparisons = [("A3", "restart"), ("A3", "clean"), ("clean", "sham"), ("perturb", "clean"), ("perturb", "sham")]
    receipts = []
    for left, right in comparisons:
        if left not in args.methods or right not in args.methods:
            continue
        expected = set(predictions.expected.get((*group, left), [])) & set(predictions.expected.get((*group, right), []))
        if not expected:
            receipts.append({"comparison": f"{left}_minus_{right}", "complete": False, "reason": "missing_run_headers_or_common_exposures"})
            continue
        path = output_file(args.output, "diagnostics", group, f"{left}_minus_{right}")
        keys = [list(frame_key(r)) for r in rows if r["frame_index"] in expected]
        if validate_completed(path, identity_sha, keys):
            receipts.append({"comparison": f"{left}_minus_{right}", "complete": True, "rows": len(keys)})
            continue
        quality = {}
        for branch in [left, right]:
            qpath = output_file(args.output, "quality", group, branch)
            if not qpath.exists():
                raise ValueError(f"Diagnostic GT metric increments require quality results first: {qpath}")
            qreceipt = json.loads(qpath.with_suffix(".receipt.json").read_text())
            if qreceipt["evaluation_identity_sha256"] != identity_sha or qreceipt["sha256"] != sha256(qpath):
                raise ValueError(f"Invalid diagnostic quality source: {qpath}")
            quality[branch] = {r["frame_index"]: r for r in jsonl(qpath)}
        header = predictions.headers[(*group, "perturb")] if left == "perturb" else predictions.headers[(*group, right)]
        start = header["start_position"]
        source_lag = header.get("diagnostics", {}).get("history_lag", 1)
        box = header.get("diagnostics", {}).get("region_xyxy", [.4, .4, .6, .6])
        w, h = METRIC_PROTOCOL["size_wh"]
        inside = torch.zeros(h, w, dtype=torch.bool, device=args.device)
        x0, y0, x1, y1 = math.floor(box[0] * w), math.floor(box[1] * h), math.ceil(box[2] * w), math.ceil(box[3] * h)
        inside[y0:y1, x0:x1] = True
        masks = {"full": torch.ones_like(inside), "perturb_box_fixed_image_coordinates": inside, "outside_perturb_box": ~inside}
        result = []
        for position, r in enumerate(rows):
            if r["frame_index"] not in expected:
                continue
            pa, pb = predictions.get(r, left), predictions.get(r, right)
            if pa is None or pb is None:
                if args.allow_partial:
                    continue
                raise ValueError(f"Missing diagnostic prediction at {frame_key(r)}")
            a, b = rgb(pa["output_path"], device=args.device), rgb(pb["output_path"], device=args.device)
            gt = rgb(sources.checked_path(r, "gt"), device=args.device)
            difference = (a - b)[0]
            abs_difference, sq_difference = difference.abs().mean(0), difference.square().mean(0)
            error_increment = ((a - gt).abs() - (b - gt).abs())[0].mean(0)
            mse_increment = ((a - gt).square() - (b - gt).square())[0].mean(0)
            region_scores = {}
            for name, mask in masks.items():
                v = abs_difference[mask]
                region_scores[name] = dict(pixels=int(mask.sum()), output_mae=float(v.mean()),
                    output_rmse=float(sq_difference[mask].mean().sqrt()), output_max_abs=float(difference[:, mask].abs().max()),
                    output_p95_mae=float(torch.quantile(v, .95)), fraction_above_1_over_255=float((v > 1 / 255).float().mean()),
                    gt_mae_increment=float(error_increment[mask].mean()), gt_mse_increment=float(mse_increment[mask].mean()))
            a_quality = quality[left][r["frame_index"]]["metrics"]["full"]
            b_quality = quality[right][r["frame_index"]]["metrics"]["full"]
            increments = {k: a_quality[k] - b_quality[k] if a_quality.get(k) is not None and b_quality.get(k) is not None else None
                          for k in ["lpips", "psnr", "ssim", "mae", "mse"]}
            with Image.open(pa["output_path"]) as ia, Image.open(pb["output_path"]) as ib:
                native_equal = np.array_equal(np.asarray(ia.convert("RGB")), np.asarray(ib.convert("RGB")))
            rhs_header = predictions.headers[(*group, right)]
            result.append({**frame_metadata(r, rows, pa), "comparison": f"{left}_minus_{right}", "left": left, "right": right,
                "source_output_sha256": [pa["output_sha256"], pb["output_sha256"]], "native_rgb_equal": native_equal,
                "lag_from_fork": position - start, "original_perturbed_image_has_left_cache": position >= start + 5 - source_lag,
                "rhs_burn_in_finished": position >= rhs_header["start_position"] + rhs_header["burn_in"],
                "left_feedback_count": pa["feedback_count"], "right_feedback_count": pb["feedback_count"],
                "gt_metric_increments": increments, "difference_regions": region_scores})
        actual_keys = [list(frame_key(r)) for r in result]
        write_result(path, result, identity_sha, actual_keys)
        receipts.append({"comparison": f"{left}_minus_{right}", "complete": actual_keys == keys, "rows": len(result),
                         "all_native_rgb_equal": all(r["native_rgb_equal"] for r in result) if result else None})
    return receipts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--flow-cache", type=Path, required=True)
    p.add_argument("--raft-weights", type=Path, default=Path("/mnt/ojc/.cache/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"))
    p.add_argument("--vgg-weights", type=Path, default=Path("/mnt/ojc/models/torch_cache/hub/checkpoints/vgg16-397923af.pth"))
    p.add_argument("--split", choices=["val", "test", "train"], required=True)
    p.add_argument("--sequence", action="append")
    p.add_argument("--step", type=int, action="append")
    p.add_argument("--edit-mode", action="append", choices=["none", "single", "multi"])
    p.add_argument("--methods", nargs="+", default=["input", "A0", "A1", "A2", "A3"])
    p.add_argument("--stage", choices=["flow", "quality", "temporal", "diagnostics", "all"], default="all")
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-partial", action="store_true", help="Engineering-only incomplete coverage; all missing rows are reported")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but it is unavailable")
    protocol = json.loads(args.protocol.read_text())
    if args.split == "test" and not protocol.get("test_evaluation_authorized", False):
        raise ValueError("Test evaluation requires a frozen protocol with test_evaluation_authorized=true")
    sources = Sources(args.manifest)
    groups = {k: rows for k, rows in sources.groups.items() if rows[0]["research_split"] == args.split
              and (args.sequence is None or k[0] in args.sequence)
              and (args.step is None or k[1] in args.step)
              and (args.edit_mode is None or k[2] in args.edit_mode)}
    if not groups:
        raise ValueError("No selected manifest sequences")
    protocol_sha = canonical_sha(protocol)
    predictions = Predictions(args.predictions, sources, protocol_sha) if args.stage != "flow" else Predictions(None, sources, protocol_sha)
    identity = {"protocol_sha256": protocol_sha, "protocol_file_sha256": sha256(args.protocol),
                "manifest_sha256": sha256(args.manifest), "metric_protocol": METRIC_PROTOCOL,
                "evaluate_sha256": sha256(__file__), "metric_utils_sha256": sha256(Path(__file__).with_name("metric_utils.py")),
                "split": args.split, "sequence_filter": args.sequence, "step_filter": args.step,
                "edit_mode_filter": args.edit_mode, "methods": args.methods,
                "allow_partial": args.allow_partial, "python": sys.version, "torch": torch.__version__,
                "torchvision": torchvision.__version__, "numpy": np.__version__, "Pillow": PIL.__version__,
                "raft_weight_sha256": sha256(args.raft_weights), "vgg_weight_sha256": sha256(args.vgg_weights),
                "deterministic_algorithms": True, "allow_tf32": False, "lpips_identity": lpips_metadata(args.vgg_weights)}
    identity_sha = digest(identity)
    args.output.mkdir(parents=True, exist_ok=True)
    identity_file = args.output / "identity.json"
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError("Output directory belongs to a different evaluation identity")
    save_json(identity_file, identity)
    flow = FlowCache(args.flow_cache, sources, args.raft_weights, args.device)
    if args.stage in ["flow", "all"]:
        seen = set()
        for group, rows in sorted(groups.items()):
            for before, after in zip(rows, rows[1:]):
                key = (before["sample_data_token"], after["sample_data_token"])
                if key in seen:
                    continue
                if after.get("gap_before") not in [None, False, "", "none", "continuous", "adjacent_sample_data_next"]:
                    raise ValueError(f"Unresolved physical gap: {frame_key(after)}")
                flow.pair(before, after, create=True)
                seen.add(key)
                if len(seen) % 20 == 0:
                    print(json.dumps({"stage": "flow", "unique_pairs": len(seen)}), flush=True)
        save_json(args.output / "flow_complete.json", {"evaluation_identity_sha256": identity_sha, "unique_pairs": len(seen)})
        # Release the substantial RAFT correlation/model allocation before LPIPS.
        flow.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.stage == "flow":
            save_json(args.output / "flow_receipt.json", {"evaluation_identity_sha256": identity_sha,
                      "stage": "flow", "unique_pairs": len(seen), "complete_requested_stage": True})
            return
    perceptual = None
    if args.stage in ["quality", "all"]:
        perceptual, lpips_identity = build_lpips(args.vgg_weights, args.device)
        save_json(args.output / "lpips_identity.json", lpips_identity)
    missing = []
    diagnostic_receipts = []
    for group, rows in sorted(groups.items()):
        for method in args.methods:
            expected_frames = list(r["frame_index"] for r in rows)
            if method in ["restart", "clean", "sham", "perturb"]:
                expected_frames = predictions.expected.get((*group, method), expected_frames)
            selected = [(r, None if method == "input" else predictions.get(r, method)) for r in rows if r["frame_index"] in expected_frames]
            absent = [frame_key(r) for r, pred in selected if method != "input" and pred is None]
            if absent:
                missing.extend({"method": method, "key": list(k)} for k in absent)
                if not args.allow_partial:
                    raise ValueError(f"Missing {len(absent)} {method} predictions in {group}; no partial results accepted")
                selected = [(r, pred) for r, pred in selected if pred is not None]
            if args.stage in ["quality", "all"]:
                path = output_file(args.output, "quality", group, method)
                keys = [list(frame_key(r)) for r, _ in selected]
                if not validate_completed(path, identity_sha, keys):
                    results = []
                    for r, pred in selected:
                        input_path = sources.checked_path(r, "input") if method == "input" else Path(pred["output_path"])
                        gt = rgb(sources.checked_path(r, "gt"), device=args.device)
                        image = rgb(input_path, device=args.device)
                        with torch.inference_mode():
                            values = quality_metrics(image, gt, sources.regions(r, args.device), perceptual)
                        results.append({**frame_metadata(r, rows, pred), "method": method, "metrics": values})
                    write_result(path, results, identity_sha, keys)
                print(json.dumps({"stage": "quality", "group": group, "method": method, "frames": len(selected)}), flush=True)
            if args.stage in ["temporal", "all"]:
                pairs = [((a, pa), (b, pb)) for (a, pa), (b, pb) in zip(selected, selected[1:]) if b["frame_index"] == a["frame_index"] + 1]
                path = output_file(args.output, "temporal", group, method)
                keys = [list(frame_key(b)) for (_, _), (b, _) in pairs]
                if not validate_completed(path, identity_sha, keys):
                    results = []
                    for (a, pa), (b, pb) in pairs:
                        previous = rgb(sources.checked_path(a, "input") if method == "input" else pa["output_path"], device=args.device)
                        current = rgb(sources.checked_path(b, "input") if method == "input" else pb["output_path"], device=args.device)
                        gt_a, gt_b = rgb(sources.checked_path(a, "gt"), device=args.device), rgb(sources.checked_path(b, "gt"), device=args.device)
                        backward, valid, cache_token = flow.pair(a, b, create=False)
                        with torch.inference_mode():
                            values = temporal_metrics(previous, current, gt_a, gt_b, backward, valid, sources.regions(b, args.device))
                        results.append({**frame_metadata(b, rows, pb), "method": method, "previous_frame_index": a["frame_index"],
                                        "dt_s": (b["timestamp_us"] - a["timestamp_us"]) / 1e6, "flow_cache_token": cache_token, "metrics": values})
                    write_result(path, results, identity_sha, keys)
                print(json.dumps({"stage": "temporal", "group": group, "method": method, "pairs": len(pairs)}), flush=True)
        if args.stage in ["diagnostics", "all"]:
            diagnostic_receipts.extend({"group": list(group), **r} for r in diagnose_group(sources, predictions, group, rows, args, identity_sha))
    save_json(args.output / f"{args.stage}_receipt.json", {"evaluation_identity_sha256": identity_sha, "stage": args.stage,
              "groups": len(groups), "methods": args.methods, "missing_predictions": missing,
              "diagnostics": diagnostic_receipts, "engineering_only": args.allow_partial,
              "complete_requested_stage": not missing and all(r["complete"] for r in diagnostic_receipts),
              "fvd": {"value": None, "reason": "4 windows and 3 independent test scenes cannot support reliable distributional video ranking"}})


if __name__ == "__main__":
    main()
