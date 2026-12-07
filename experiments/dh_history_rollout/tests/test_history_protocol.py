"""Meaningful CPU checks for causal history, crash recovery and branch isolation."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from history_protocol import (diagnostic_positions, history_paths, physical_seed,
    perturb_rgb_png, sha256_file, load_committed_records)
from run_inference import run_branch, branch_directory


class CausalProtocolTest(unittest.TestCase):
    def test_four_frame_burnin_and_raw_input_semantics(self):
        rows = [{"paths": {"input": f"edited_{i}", "gt": f"gt_{i}", "target": f"raw_{i}"}}
                for i in range(12)]
        self.assertEqual(history_paths("A1", rows, 3, 0, []), [])
        self.assertEqual(history_paths("A1", rows, 4, 0, []), ["gt_3", "gt_2", "gt_1", "gt_0"])
        self.assertEqual(history_paths("A2", rows, 4, 0, []), ["edited_3", "edited_2", "edited_1", "edited_0"])
        self.assertEqual(history_paths("restart", rows, 8, 5, ["p5", "p6", "p7"]), [])
        self.assertEqual(history_paths("restart", rows, 9, 5, ["p5", "p6", "p7", "p8"]),
                         ["p8", "p7", "p6", "p5"])
        self.assertEqual(history_paths("A0", rows, 11, 0, list(range(11))), [])

    def test_perturbed_history_exits_after_four_calls(self):
        initial = ["h0", "h1", "h2", "perturbed"]
        for count in range(5):
            refs = history_paths("perturb", [], 10 + count, 10,
                                 [f"new{x}" for x in range(count)], initial)
            self.assertEqual("perturbed" in refs, count < 4)

    def test_physical_seed_ignores_branch_and_condition(self):
        row = dict(sequence_id="s", sample_data_token="t", timestamp_us=13,
                   reconstruction_step=5000, branch="A1")
        alternate = dict(row, reconstruction_step=30000, branch="perturb")
        self.assertEqual(physical_seed(row, 42), physical_seed(alternate, 42))
        self.assertNotEqual(physical_seed(row, 42), physical_seed(dict(row, sample_data_token="u"), 42))

    def test_sham_and_locality(self):
        with tempfile.TemporaryDirectory() as folder:
            source, sham, perturbed = [Path(folder) / n for n in ("src.png", "sham.png", "perturbed.png")]
            Image.new("RGB", (20, 20), (100, 150, 200)).save(source)
            perturb_rgb_png(source, sham, [.25, .25, .75, .75], [0, 0, 0])
            perturb_rgb_png(source, perturbed, [.25, .25, .75, .75], [8, 8, 8])
            self.assertEqual(sha256_file(source), sha256_file(sham))
            self.assertEqual(ImageChops.difference(Image.open(source), Image.open(perturbed)).getbbox(), (5, 5, 15, 15))

    def test_resume_equivalence_and_diagnostic_forks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = ("sequence", 5000, "multi")
            rows = []
            for i in range(24):
                path = root / f"input_{i}.png"
                Image.new("RGB", (20, 20), (20 + i, 60 + i, 100 + i)).save(path)
                rows.append(dict(sequence_id="sequence", frame_index=i, scene="scene", log_token="log",
                    camera="CAM_FRONT", sample_data_token=str(i), timestamp_us=i * 80000,
                    research_split="val", reconstruction_step=5000, edit_mode="multi",
                    paths={"input": str(path), "target": str(path), "gt": str(path)}))
            protocol = {"inference": {"seed": 42}, "diagnostics": {
                "restart_fraction": .5, "perturb_fraction": 1/3,
                "history_lag": 1, "region_xyxy": [.25, .25, .75, .75],
                "delta_rgb_8bit": [8, 8, 8], "minimum_followup_frames": 12}}
            args = argparse.Namespace(output_root=root / "resumed", model_path=root / "model.pkl",
                                      model_sha256="model_sha", max_frames=3)
            runtime = {"upstream_model_source_sha256": "upstream_sha"}

            def fake_predict(row, references):
                # Deliberately history-dependent stand-in to verify runner
                # bookkeeping, not a claim about the neural model's behavior.
                image = Image.open(row["paths"]["input"]).convert("RGB")
                for path in references:
                    image = Image.blend(image, Image.open(path).convert("RGB"), .5)
                return image, {"original_size": [20, 20], "seconds": 0.0}

            run_branch(args, protocol, "manifest_sha", key, rows, "A3", fake_predict, runtime)
            args.max_frames = None
            run_branch(args, protocol, "manifest_sha", key, rows, "A3", fake_predict, runtime)
            baseline = branch_directory(args.output_root, key, "A3")
            resumed = load_committed_records(baseline / "predictions.jsonl", list(range(24)), baseline)
            fresh_args = argparse.Namespace(**vars(args))
            fresh_args.output_root = root / "fresh"
            run_branch(fresh_args, protocol, "manifest_sha", key, rows, "A3", fake_predict, runtime)
            fresh_dir = branch_directory(fresh_args.output_root, key, "A3")
            fresh = load_committed_records(fresh_dir / "predictions.jsonl", list(range(24)), fresh_dir)
            self.assertEqual([r["output_sha256"] for r in resumed], [r["output_sha256"] for r in fresh])
            for branch in ("clean", "sham", "perturb", "restart"):
                result = run_branch(args, protocol, "manifest_sha", key, rows, branch, fake_predict, runtime)
                self.assertEqual(result["status"], "complete")
            restart_dir = branch_directory(args.output_root, key, "restart")
            restart_records = load_committed_records(restart_dir / "predictions.jsonl", list(range(12, 24)), restart_dir)
            self.assertEqual([len(r["history"]) for r in restart_records[:5]], [0, 0, 0, 0, 4])
            # A committed output is immutable; silent reuse must fail closed.
            Image.new("RGB", (20, 20)).save(baseline / "000005.png")
            with self.assertRaises(ValueError):
                run_branch(args, protocol, "manifest_sha", key, rows, "A3", fake_predict, runtime)


if __name__ == "__main__":
    unittest.main()
