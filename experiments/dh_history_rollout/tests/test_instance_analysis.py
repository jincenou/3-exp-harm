"""Synthetic CPU checks; no dataset or neural model is read."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_instances import (analyze, boundary_band, compare_features, digest_file,
                              image_features, sobel_magnitude, visible_mask)


class InstanceAnalysisTest(unittest.TestCase):
    def test_constant_color_and_zero_texture(self):
        config_weights = [.2126, .7152, .0722]
        rgb = np.full((16, 16, 3), .2, dtype=np.float32)
        changed = rgb + .1
        mask = np.zeros((16, 16), dtype=bool)
        mask[4:12, 4:12] = True
        boundary = boundary_band(mask, 1)
        g1, g2 = [sobel_magnitude(x, config_weights) for x in (rgb, changed)]
        first = image_features(rgb, g1, mask, boundary, .05)
        second = image_features(changed, g2, mask, boundary, .05)
        comparison = compare_features(second, first, g2, g1, boundary)
        self.assertAlmostEqual(comparison["mean_rgb_delta_l1"], .1, places=6)
        self.assertAlmostEqual(first["texture_sobel_mean"], 0, places=6)
        self.assertAlmostEqual(second["boundary_edge_fraction"], 0, places=6)

    def test_boundary_and_empty_mask(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[2:6, 2:6] = True
        self.assertEqual(int(boundary_band(mask, 1).sum()), 32)
        rgb = np.zeros((8, 8, 3), dtype=np.float32)
        rgb[:, 4:] = 1
        gradient = sobel_magnitude(rgb, [.2126, .7152, .0722])
        self.assertAlmostEqual(float(gradient[:, 3:5].mean()), .5, places=6)
        empty = np.zeros_like(mask)
        self.assertTrue(all(x is None for x in image_features(rgb, gradient, empty, empty, .05).values()))

    def test_union_zero_visibility_events_and_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = json.loads((Path(__file__).resolve().parents[1] / "configs/instance_analysis_v1.json").read_text())
            config["image_size"] = [16, 16]
            config["boundary_radius_pixels"] = 1
            config_path = root / "synthetic_config.json"
            config_path.write_text(json.dumps(config))
            manifest = root / "manifest.jsonl"
            prediction_root = root / "predictions"
            prediction_root.mkdir()
            rows, predictions = [], []
            for frame in range(3):
                gt = root / f"gt{frame}.png"
                Image.new("RGB", (16, 16), (64, 64, 64)).save(gt)
                for step in (5000, 30000):
                    source = root / f"input{frame}_{step}.png"
                    Image.new("RGB", (16, 16), (80 + frame, 80 + frame, 80 + frame)).save(source)
                    alpha = np.zeros((16, 16), dtype=np.uint8)
                    active = frame != 1
                    if active:
                        x = 4 if step == 5000 else 6
                        alpha[4:8, x:x+4] = 255
                    mask_path = root / f"mask{frame}_{step}.png"
                    Image.fromarray(alpha).save(mask_path)
                    row = dict(sequence_id="s", frame_index=frame, scene="scene", log_token="log", camera="CAM_FRONT",
                        sample_data_token=f"token{frame}", timestamp_us=frame*100000, research_split="val",
                        reconstruction_step=step, edit_mode="multi", active_instance_tokens=["object"] if active else [],
                        paths={"input": str(source), "gt": str(gt), "masks": {"instance_object_alpha": str(mask_path)}},
                        file_sha256={"input": digest_file(source), "gt": digest_file(gt),
                                     "masks": {"instance_object_alpha": digest_file(mask_path)}},
                        events=[{"event":"occluded", "instance_token":"object"}] if frame==1 else [])
                    rows.append(row)
                    for branch in config["branches"]:
                        output = prediction_root / f"{frame}_{step}_{branch}.png"
                        Image.new("RGB", (16, 16), (90 + frame, 90 + frame, 90 + frame)).save(output)
                        predictions.append({**{k:row[k] for k in ("sequence_id", "frame_index", "reconstruction_step", "edit_mode")},
                            "branch": branch, "output_path": str(output), "output_sha256": digest_file(output),
                            "protocol_sha256": "synthetic_protocol"})
            manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            (prediction_root/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in predictions))
            args = argparse.Namespace(config=config_path, config_sha256=digest_file(config_path), data_root=root,
                manifest=manifest, predictions_root=prediction_root, output_root=root/"analysis", sequence=None,
                split=None, allow_partial=False)
            with contextlib.redirect_stdout(io.StringIO()):
                result=analyze(args)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["records"], {"measured":16, "N/A_zero_condition_visibility":8})
            outputs=[json.loads(x) for x in (args.output_root/"instances.jsonl").read_text().splitlines()]
            self.assertEqual({x["common_visible_pixels_eval"] for x in outputs if x["frame_index"]==0}, {24})
            self.assertTrue(all(x["features"]["output"]["mean_rgb"] is None for x in outputs if x["frame_index"]==1))
            self.assertTrue(all(x["temporal_delta"]["output"]["mean_rgb_delta"] is None for x in outputs if x["frame_index"]==2))
            self.assertTrue(all(x["nearby_events"] for x in outputs))
            import csv
            with (args.output_root/"instances.csv").open() as handle:
                csv_rows=list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows),24)
            self.assertIn("features.output.mean_rgb.r",csv_rows[0])
            # Also exercise the independent coverage verifier/report generator
            # with the complete synthetic condition grid.
            import shutil
            import summarize_instances as summarizer
            results_root=root/"results"
            results_root.mkdir()
            shutil.move(str(args.output_root),str(results_root/"s"))
            (root/"audit").mkdir()
            (root/"audit/data_long_v1_frames.jsonl").write_text(manifest.read_text())
            (root/"audit/instance_source_inventory.json").write_text(json.dumps({"sequences":[{
                "sequence_id":"s","scene":"scene","research_split":"val","frames":3,"instances":1,
                "instance_inventory":[{"instance_token":"object"}]}]}))
            (root/"audit/instance_visibility_expectations.json").write_text(json.dumps({"status":"passed","checks":[{
                "sequence_id":"s","frame_index":frame,"stage":stage,"instance_token":"object",
                "source_visible_pixels_quantized":16 if frame!=1 else 0} for frame in range(3) for stage in (5000,30000)]}))
            old_root,old_sha,old_argv=summarizer.ROOT,summarizer.CONFIG_SHA,sys.argv
            try:
                summarizer.ROOT=root
                summarizer.CONFIG_SHA=digest_file(config_path)
                sys.argv=["summarize_instances.py","--results-root",str(results_root),"--report",str(root/"report.md")]
                with contextlib.redirect_stdout(io.StringIO()):
                    summarizer.main()
            finally:
                summarizer.ROOT,summarizer.CONFIG_SHA,sys.argv=old_root,old_sha,old_argv
            verification=json.loads((results_root/"verification.json").read_text())
            self.assertEqual(verification["status"],"passed")
            self.assertEqual(verification["total_rows"],24)


if __name__ == "__main__":
    unittest.main()
