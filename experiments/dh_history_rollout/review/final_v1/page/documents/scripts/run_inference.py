#!/usr/bin/env python3
"""Run frozen Harmonizer A0–A3 and preregistered causal diagnostics.

Use --plan to inspect work without importing torch. Run from the upstream src
working directory when its Cosmos checkpoint paths are relative.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from history_protocol import (MAIN_BRANCHES, DIAGNOSTIC_BRANCHES, atomic_json,
    canonical_sha, diagnostic_positions, history_paths, load_committed_records,
    perturb_rgb_png, physical_seed, read_groups, sha256_file, validate_protocol)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--official-src", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--branches", nargs="+", choices=MAIN_BRANCHES + DIAGNOSTIC_BRANCHES,
                        default=list(MAIN_BRANCHES))
    parser.add_argument("--split", nargs="+")
    parser.add_argument("--sequence", nargs="+")
    parser.add_argument("--scene", nargs="+")
    parser.add_argument("--step", nargs="+", type=int)
    parser.add_argument("--edit-mode", nargs="+")
    parser.add_argument("--max-frames", type=int,
                        help="Smoke only: cap frames in this invocation; resume preserves full-window identity")
    parser.add_argument("--plan", action="store_true")
    return parser.parse_args()


def selected_groups(args):
    groups = read_groups(args.manifest, args.data_root)
    selected = []
    for key, rows in sorted(groups.items()):
        first = rows[0]
        if any(allowed and value not in allowed for allowed, value in (
            (args.split, first["research_split"]), (args.sequence, key[0]),
            (args.scene, first["scene"]), (args.step, key[1]), (args.edit_mode, key[2]))):
            continue
        selected.append((key, rows))
    if not selected:
        raise ValueError("No sequences match the requested filters")
    return selected


def checked_source(path, expected=None):
    actual = sha256_file(path)
    if expected and actual != expected:
        raise ValueError(f"Source SHA mismatch: {path}")
    return {"path": str(path), "sha256": actual}


def verify_code_identity(args, protocol, require_frozen=False):
    source_paths = {"run_inference.py": Path(__file__),
        "history_protocol.py": Path(__file__).with_name("history_protocol.py"),
        "official_inference_pix2pix_turbo_harmonizer.py": args.official_src / "inference_pix2pix_turbo_harmonizer.py",
        "official_pix2pix_turbo_harmonizer.py": args.official_src / "pix2pix_turbo_harmonizer.py"}
    actual = {name: sha256_file(path) for name, path in source_paths.items()}
    expected = protocol.get("code_sha256", {})
    if require_frozen and set(actual) - set(expected):
        raise ValueError("Test evaluation requires all four inference code_sha256 entries")
    for name, digest in expected.items():
        if name in actual and actual[name] != digest:
            raise ValueError(f"Inference source changed after protocol freeze: {name}")
    official_root = args.official_src.resolve().parent
    commit = subprocess.check_output(["git", "-c", f"safe.directory={official_root}",
        "-C", str(official_root), "rev-parse", "HEAD"], text=True).strip()
    if commit != protocol.get("official_commit"):
        raise ValueError(f"Official commit differs from frozen protocol: {commit}")
    if args.model_sha256 != protocol.get("model_sha256"):
        raise ValueError("CLI model SHA differs from frozen protocol")
    return {"official_commit": commit, "code_sha256": actual}


def initialize_model(args, protocol):
    # Must be set before CUDA context creation for deterministic matrix products.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import numpy as np
    from PIL import Image
    from torchvision import transforms
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available; GPU experiment has not started")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(protocol["inference"]["seed"])
    sys.path.insert(0, str(args.official_src.resolve()))
    import pix2pix_turbo_harmonizer as upstream

    load_audit = []
    original_load = torch.nn.Module.load_state_dict

    def checked_load(module, state, *pargs, **kwargs):
        result = original_load(module, state, *pargs, **kwargs)
        parameters = dict(module.named_parameters())
        entry = {"module": type(module).__module__ + "." + type(module).__name__,
                 "missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys),
                 "missing_parameters": sorted(set(parameters) & set(result.missing_keys)),
                 "parameter_count": sum(p.numel() for p in parameters.values()),
                 "loaded_tensor_count": len(state)}
        load_audit.append(entry)
        if entry["missing_parameters"]:
            raise RuntimeError(f"Checkpoint did not load model parameters: {entry}")
        return result

    torch.nn.Module.load_state_dict = checked_load
    try:
        model = upstream.Pix2Pix_Turbo(pretrained_path=str(args.model_path.resolve()),
            timestep=250, train_full_unet=True, freeze_vae=False,
            vae_skip_connection=False, use_sched=protocol["inference"].get("use_sched", True),
            device=torch.device("cuda:0"), dtype=torch.bfloat16)
    finally:
        torch.nn.Module.load_state_dict = original_load
    model.set_eval()
    model.eval().requires_grad_(False)
    model.to(device="cuda:0", dtype=torch.bfloat16)
    explicit_eval_overrides = []
    for name, module in model.named_modules():
        if not module.training:
            continue
        # Cosmos freezes these parameter-free condition mappers by replacing
        # train() with a no-op; that leaves their bookkeeping flag at True.
        # Their inspected forward only remaps/casts an existing tensor. Set
        # the desired flag via the base method, without changing forward.
        if name not in {"unet.conditioner.embedders.fps", "unet.conditioner.embedders.padding_mask",
                        "unet.conditioner.embedders.text"} or next(module.parameters(), None) is not None:
            raise RuntimeError(f"Unexpected module still in training mode: {name} ({type(module)})")
        explicit_eval_overrides.append({"name": name, "class": type(module).__name__,
                                       "instance_train_source": inspect.getsource(module.train)})
        torch.nn.Module.train(module, False)
    if any(p.requires_grad for p in model.parameters()) or any(m.training for m in model.modules()):
        raise RuntimeError("Model is not fully frozen/eval")

    encode_runtime = []
    dit_runtime = []
    if not hasattr(model.unet, "dit"):
        raise RuntimeError("Cannot identify DiT module for single-forward audit")
    model.unet.dit.register_forward_hook(lambda module, inputs, output: dit_runtime.append(1))
    original_encode = model.vae_encode

    def encode_with_rng_audit(state):
        cpu_before, cuda_before = torch.get_rng_state(), torch.cuda.get_rng_state()
        result = original_encode(state)
        encode_runtime.append({"cpu_rng_changed": not torch.equal(cpu_before, torch.get_rng_state()),
            "cuda_rng_changed": not torch.equal(cuda_before, torch.cuda.get_rng_state()),
            "input_shape": list(state.shape), "latent_shape": list(result.shape)})
        return result

    model.vae_encode = encode_with_rng_audit
    try:
        encode_source = inspect.getsource(model.vae.encode)
    except (OSError, TypeError):
        encode_source = "Source unavailable; per-forward RNG consumption is recorded."
    runtime = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
        "pillow": Image.__version__, "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "unavailable")),
        "parameter_count": sum(p.numel() for p in model.parameters()), "trainable_parameters": 0,
        "all_modules_eval": True, "load_audit": load_audit,
        "explicit_eval_overrides": explicit_eval_overrides,
        "tokenizer_class": type(model.vae).__module__ + "." + type(model.vae).__name__,
        "tokenizer_encode_source": encode_source,
        "upstream_model_source_sha256": sha256_file(upstream.__file__),
        "deterministic_algorithms": True, "allow_tf32": False,
        "seed_policy": protocol["inference"]["seed_policy"]}

    def predict(row, references):
        seed = physical_seed(row, protocol["inference"]["seed"])
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        tensors = []
        original_size = None
        for path in [row["paths"]["input"]] + list(references):
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            if original_size is None:
                original_size = image.size
            image = image.resize((1024, 576), Image.Resampling.BILINEAR)
            tensor = transforms.ToTensor()(image)
            tensor = transforms.Normalize([0.5], [0.5])(tensor)
            tensors.append(tensor)
        stacked = torch.stack(tensors, dim=1).unsqueeze(0).to("cuda:0", torch.bfloat16)
        if tuple(stacked.shape) != (1, 3, 1 + len(references), 576, 1024):
            raise RuntimeError("Invalid model input dimensions")
        encode_runtime.clear()
        dit_runtime.clear()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with torch.no_grad():
            output = model(stacked).float()
        if len(dit_runtime) != 1:
            raise RuntimeError(f"Expected exactly one DiT forward, observed {len(dit_runtime)}")
        if not torch.isfinite(output).all().item():
            raise RuntimeError("Non-finite model prediction")
        current = (output[0, :, 0].cpu() * 0.5 + 0.5).clamp(0, 1)
        # torchvision's float ToPILImage multiplies by 255 then uint8 truncates;
        # upstream PIL RGB resize's default is BICUBIC, made explicit here.
        image = transforms.ToPILImage()(current).resize(original_size, Image.Resampling.BICUBIC)
        return image, {"seed": seed, "input_shape": list(stacked.shape),
            "output_shape": list(output.shape), "original_size": list(original_size),
            "seconds": time.monotonic() - started,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            "dit_forward_count": len(dit_runtime),
            "vae_encode_rng": list(encode_runtime)}

    return predict, runtime


def branch_directory(root, key, branch):
    return root / key[0] / f"step{key[1]}" / key[2] / branch


def run_branch(args, protocol, manifest_sha, key, rows, branch, predict, runtime):
    directory = branch_directory(args.output_root.resolve(), key, branch)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another worker owns branch {directory}") from error
        return _run_branch(args, protocol, manifest_sha, key, rows, branch, predict, runtime)


def _run_branch(args, protocol, manifest_sha, key, rows, branch, predict, runtime):
    directory = branch_directory(args.output_root.resolve(), key, branch)
    directory.mkdir(parents=True, exist_ok=True)
    start = 0
    end = len(rows)
    initial_history = []
    diagnostics = None
    if branch in DIAGNOSTIC_BRANCHES:
        restart, perturb, diagnostics = diagnostic_positions(rows, protocol)
        start = restart if branch == "restart" else perturb
        if branch != "restart":
            end = min(len(rows), start + int(diagnostics.get("followup_frames", len(rows))))
        if branch != "restart":
            baseline_dir = branch_directory(args.output_root.resolve(), key, "A3")
            baseline_header = json.loads((baseline_dir / "run.json").read_text())
            if baseline_header["protocol_sha256"] != canonical_sha(protocol):
                raise ValueError("A3 baseline uses a different protocol")
            if baseline_header["manifest_sha256"] != manifest_sha:
                raise ValueError("A3 baseline uses a different manifest")
            if baseline_header["model_sha256"] != args.model_sha256:
                raise ValueError("A3 baseline uses a different checkpoint")
            baseline = load_committed_records(baseline_dir / "predictions.jsonl", list(range(len(rows))), baseline_dir)
            if len(baseline) < start:
                raise ValueError("A3 baseline has not reached the registered fork")
            initial_history = [r["output_path"] for r in baseline[start - 4:start]]
    initial_sources = [checked_source(path) for path in initial_history]
    header = {"schema_version": 1, "protocol_sha256": canonical_sha(protocol),
        "manifest_sha256": manifest_sha, "model_sha256": args.model_sha256,
        "model_path": str(args.model_path.resolve()), "key": list(key), "branch": branch,
        "start_position": start, "end_position_exclusive": end, "total_window_frames": len(rows),
        "expected_frame_indices": [row["frame_index"] for row in rows[start:end]],
        "burn_in": 4 if branch in ("A0", "A1", "A2", "A3", "restart") else 0,
        "selected_rows_sha256": canonical_sha(rows), "initial_history": initial_sources,
        "diagnostics": diagnostics,
        "runner_sha256": sha256_file(__file__),
        "history_protocol_sha256": sha256_file(Path(__file__).with_name("history_protocol.py")),
        "upstream_model_source_sha256": runtime["upstream_model_source_sha256"],
        "execution_signature": {name: runtime.get(name) for name in (
            "python", "torch", "numpy", "pillow", "cuda", "gpu_name", "tokenizer_class",
            "tokenizer_encode_source", "deterministic_algorithms", "allow_tf32", "code_sha256")}}
    header_path = directory / "run.json"
    if header_path.exists():
        if json.loads(header_path.read_text()) != header:
            raise ValueError(f"Run identity changed; use a new output root: {directory}")
    else:
        if list(directory.glob("*.png")) or (directory / "predictions.jsonl").exists():
            raise ValueError(f"Unidentified preexisting outputs: {directory}")
        atomic_json(header_path, header)
        atomic_json(directory / "runtime.json", runtime)
    if branch in ("sham", "perturb"):
        lag = int(diagnostics["history_lag"])
        source = initial_history[-lag]
        destination = directory / "history_seed" / f"lag{lag}.png"
        delta = diagnostics["delta_rgb_8bit"] if branch == "perturb" else [0, 0, 0]
        previous_sha = sha256_file(destination) if destination.exists() else None
        box = perturb_rgb_png(source, destination, diagnostics["region_xyxy"], delta)
        if previous_sha and sha256_file(destination) != previous_sha:
            raise ValueError("Seed history regeneration changed")
        initial_history[-lag] = str(destination)
        atomic_json(directory / "perturbation.json", {"source": source, "destination": str(destination),
            "box_xyxy_pixels": box, "delta_rgb_8bit": delta, "fork_position": start,
            "source_lag": lag, "first_position_original_image_absent": start + 5 - lag})

    positions = list(range(start, end))
    journal = directory / "predictions.jsonl"
    committed = load_committed_records(journal, positions, directory)
    generated = [record["output_path"] for record in committed]
    # A single uncommitted final PNG can exist after a crash between PNG rename
    # and journal fsync. It is overwritten from the same committed causal state.
    permitted = {Path(path).name for path in generated}
    if len(committed) < len(positions):
        permitted.add(f"{rows[positions[len(committed)]]['frame_index']:06d}.png")
    unexpected = {p.name for p in directory.glob("*.png")} - permitted
    if unexpected:
        raise ValueError(f"Unjournaled/foreign output files: {unexpected}")
    completed_this_call = 0
    for position in positions[len(committed):]:
        if args.max_frames is not None and completed_this_call >= args.max_frames:
            break
        row = rows[position]
        references = history_paths(branch, rows, position, start, generated, initial_history)
        source = checked_source(row["paths"]["input"], row.get("file_sha256", {}).get("input"))
        history_sources = []
        for reference_index, path in enumerate(references):
            expected = None
            if branch in ("A1", "A2"):
                role = "gt" if branch == "A1" else "input"
                expected = rows[position - reference_index - 1].get("file_sha256", {}).get(role)
            history_sources.append(checked_source(path, expected))
        image, measurement = predict(row, references)
        output = directory / f"{row['frame_index']:06d}.png"
        temporary = output.with_name(output.name + ".tmp")
        image.save(temporary, format="PNG")
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        feedback_count = max(0, position - start - 3)
        if branch == "A0":
            feedback_count = 0
        elif initial_history:
            feedback_count = position - 3
        record = {field: row[field] for field in ("sequence_id", "frame_index", "scene", "log_token",
            "camera", "sample_data_token", "timestamp_us", "research_split", "reconstruction_step", "edit_mode")}
        record.update({"branch": branch, "position": position, "output_path": str(output),
            "output_sha256": sha256_file(output), "input": source, "history": history_sources,
            "history_lags_seconds": [(row["timestamp_us"] - rows[position - lag]["timestamp_us"]) / 1e6
                                      for lag in range(1, len(references) + 1)],
            "relative_time_s": (row["timestamp_us"] - rows[0]["timestamp_us"]) / 1e6,
            "feedback_count": feedback_count, "branch_frames_processed": position - start + 1,
            "protocol_sha256": canonical_sha(protocol), "is_smoke_invocation": args.max_frames is not None,
            "inserted_count": row.get("inserted_count", len(row.get("active_instance_tokens", []))),
            "events": row.get("events", []), **measurement})
        with journal.open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        generated.append(str(output))
        committed.append(record)
        completed_this_call += 1
        print(json.dumps({"key": key, "branch": branch, "position": position,
                          "total": len(rows), "seconds": measurement["seconds"]}), flush=True)
    status = "complete" if len(committed) == len(positions) else "partial"
    summary = {"status": status, "branch": branch, "committed_frames": len(committed),
        "expected_frames": len(positions), "start_position": start, "end_position_exclusive": end,
        "protocol_sha256": canonical_sha(protocol), "seconds": sum(r["seconds"] for r in committed)}
    if branch in ("clean", "sham") and status == "complete":
        baseline_dir = branch_directory(args.output_root.resolve(), key, "A3")
        baseline = load_committed_records(baseline_dir / "predictions.jsonl", list(range(len(rows))), baseline_dir)
        by_position = {record["position"]: record for record in baseline}
        mismatched = [record["position"] for record in committed
                      if record["position"] not in by_position or
                      record["output_sha256"] != by_position[record["position"]]["output_sha256"]]
        summary["a3_bitwise_mismatch_positions"] = mismatched
        if mismatched:
            summary["status"] = "failed_sham_or_clean_equivalence"
            atomic_json(directory / "summary.json", summary)
            raise RuntimeError(f"Clean/sham differs from A3 at {mismatched[:10]}")
    atomic_json(directory / "summary.json", summary)
    return summary


def main():
    args = arguments()
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol)
    selected = selected_groups(args)
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be positive")
    branches = sorted(set(args.branches), key=lambda branch: (MAIN_BRANCHES + DIAGNOSTIC_BRANCHES).index(branch))
    manifest_sha = sha256_file(args.manifest)
    plan = []
    for key, rows in selected:
        for branch in branches:
            start = 0
            end = len(rows)
            if branch in DIAGNOSTIC_BRANCHES:
                restart, perturb, diagnostic = diagnostic_positions(rows, protocol)
                start = restart if branch == "restart" else perturb
                if branch != "restart":
                    end = min(end, start + int(diagnostic.get("followup_frames", end)))
            plan.append({"key": key, "split": rows[0]["research_split"], "branch": branch,
                         "frames": end - start, "start_position": start, "end_position_exclusive": end})
    if args.plan:
        print(json.dumps({"protocol_sha256": canonical_sha(protocol), "manifest_sha256": manifest_sha,
                          "plan": plan, "total_forward_frames": sum(p["frames"] for p in plan)}, indent=2))
        return
    test_requested = any(rows[0]["research_split"] == "test" for _, rows in selected)
    if test_requested and protocol.get("test_evaluation_authorized") is not True:
        raise ValueError("Test inference is gated until protocol.test_evaluation_authorized is true")
    code_identity = verify_code_identity(args, protocol, require_frozen=test_requested)
    if sha256_file(args.model_path) != args.model_sha256:
        raise ValueError("Model checksum mismatch")
    predict, runtime = initialize_model(args, protocol)
    runtime.update(code_identity)
    for key, rows in selected:
        for branch in branches:
            run_branch(args, protocol, manifest_sha, key, rows, branch, predict, runtime)


if __name__ == "__main__":
    main()
