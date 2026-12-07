"""Run the unchanged upstream main loop against the validated runner's A0/A3.

Only model construction is reused to avoid a second 5 GB checkpoint load. The
upstream preprocessing, stacking, postprocessing and RGB file history remain
unaltered. Per-exposure seeds match the frozen experimental protocol.
"""
import argparse
import inspect
import json
from pathlib import Path
import random
import shutil
import sys

from history_protocol import atomic_json, physical_seed, read_groups, sha256_file
from run_inference import initialize_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--official-src", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--runner-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    selected = [(key, rows) for key, rows in read_groups(args.manifest).items() if key[0] == args.sequence]
    if len(selected) != 1:
        raise ValueError("Equivalence check requires exactly one selected data condition")
    key, rows = selected[0]
    if rows[0]["research_split"] != "val":
        raise ValueError("Equivalence check is restricted to val")
    if len(rows) < 5:
        raise ValueError("Need V=1 and V=5 frames")
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    args.output_root.mkdir(parents=True)
    predict, runtime = initialize_model(args, protocol)
    model = inspect.getclosurevars(predict).nonlocals["model"]
    import numpy as np
    import torch
    import inference_pix2pix_turbo_harmonizer as upstream
    input_dir = args.output_root.resolve() / "input"
    input_dir.mkdir()
    for row in rows:
        shutil.copyfile(row["paths"]["input"], input_dir / f"{row['frame_index']:06d}.png")
    upstream.Pix2Pix_Turbo = lambda **kwargs: model
    original_forward = model.forward
    reports = []
    for branch in ("A0", "A3"):
        calls = []

        def aligned_forward(tensor):
            row = rows[len(calls)]
            seed = physical_seed(row, protocol["inference"]["seed"])
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            expected_views = 1 if branch == "A0" or len(calls) < 4 else 5
            if tuple(tensor.shape) != (1, 3, expected_views, 576, 1024):
                raise RuntimeError("Official forward shape changed")
            calls.append({"frame_index": row["frame_index"], "shape": list(tensor.shape), "seed": seed})
            return original_forward(tensor)

        model.forward = aligned_forward
        sys.argv = ["inference_pix2pix_turbo_harmonizer.py", "--input_image", str(input_dir),
                    "--model_path", str(args.model_path), "--model_identifier", branch,
                    "--timestep", "250", "--resolution", "1024", "--use_sched"]
        if branch == "A0":
            sys.argv.append("--nontemporal")
        upstream.main()
        matched = []
        for row in rows:
            filename = f"{row['frame_index']:06d}.png"
            official = args.output_root / f"input_{branch}" / filename
            runner = args.runner_root / key[0] / f"step{key[1]}" / key[2] / branch / filename
            matched.append({"frame_index": row["frame_index"], "official": str(official),
                "runner": str(runner), "official_sha256": sha256_file(official),
                "runner_sha256": sha256_file(runner)})
        mismatches = [row["frame_index"] for row in matched if row["official_sha256"] != row["runner_sha256"]]
        reports.append({"branch": branch, "forwards": calls, "png_comparisons": matched, "mismatches": mismatches})
    result = {"status": "passed" if all(not r["mismatches"] for r in reports) else "failed",
              "protocol_sha256": sha256_file(args.protocol), "reports": reports,
              "official_inference_sha256": sha256_file(args.official_src / "inference_pix2pix_turbo_harmonizer.py"),
              "runtime": runtime}
    atomic_json(args.output_root / "equivalence.json", result)
    print(json.dumps({"status": result["status"], "frames_compared": sum(len(r["png_comparisons"]) for r in reports)}))
    if result["status"] != "passed":
        raise RuntimeError("Runner output differs from official entrypoint")


if __name__ == "__main__":
    main()
