"""CPU-only artifact validation tests; all fixture mutations stay in TemporaryDirectory."""

import copy
import base64
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from provenance import METRICS, locked, sha, validate_checkpoint, validate_evaluation


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def make_root(path, method="B3"):
    """Create an isolated locked root; return config/manifest/identity/checkpoint.

    No final.pt is created. Callers may torch.save the checkpoint template to test
    recovery paths without importing torch into this standard-library fixture.
    """
    root = Path(path)
    config = dict(train_steps=1500, world_size=1, resolution=[576, 1024],
                  history_frames=0, diffusion_forward_calls=1)
    write_json(root / "config.json", config)
    (root / "checkpoints").mkdir(exist_ok=True)
    (root / "checkpoints/init.pt").write_bytes(b"fixture initialization")
    (root / "audit").mkdir(exist_ok=True)
    manifest = [dict(exposure_id=f"pair{i}", scene=f"scene{i // 2}", camera="CAM_FRONT",
                     edited=bool(i % 2), bbox=[1, 2, 30, 40] if i % 2 else None)
                for i in range(4)]
    for split in ("train", "val", "test"):
        (root / "audit" / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in manifest))
    write_json(root / "audit/ready.json", dict(
        approved_for_pilot=True, config_sha256=sha(root / "config.json"),
        init_sha256=sha(root / "checkpoints/init.pt"),
        manifest_sha256={split: sha(root / "audit" / f"{split}.jsonl")
                         for split in ("train", "val", "test")}))
    identity = locked(root)
    checkpoint = dict(method=method, step=1500, world_size=1,
                      adapter={"fixture.weight": [0.0]}, optimizer={},
                      config_sha256=identity["config_sha256"],
                      train_sha256=identity["manifest_sha256"]["train"])
    (root / "runs" / method).mkdir(parents=True, exist_ok=True)
    return dict(config=config, manifest=manifest, identity=identity, checkpoint=checkpoint)


class ProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = make_root(self.root)
        self.config = fixture["config"]
        self.manifest = fixture["manifest"]
        self.identity = fixture["identity"]
        self.checkpoint = fixture["checkpoint"]
        (self.root / "runs/B3/final.pt").write_bytes(b"fixture final checkpoint")
        self.folder = self.root / "runs/evaluation/test/B3"
        (self.folder / "images").mkdir(parents=True)
        self.records = []
        for row in self.manifest:
            values = {name: 0.25 if row["bbox"] or not name.startswith("asset_") else None
                      for name in METRICS}
            self.records.append(dict(id=row["exposure_id"], scene=row["scene"], camera=row["camera"],
                                     edited=row["edited"], dit_calls=1, seconds=0.1,
                                     peak_gpu_bytes=10, **values))
            (self.folder / "images" / f'{row["exposure_id"]}.png').write_bytes(base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jBuoAAAAASUVORK5CYII="))
        group_metrics = {name: 0.25 for name in METRICS if not name.startswith("asset_")}
        self.summary = dict(method="B3", split="test", engineering_only=False,
                            config_sha256=self.identity["config_sha256"],
                            initial_sha256=self.identity["initial_sha256"],
                            manifest_sha256=self.identity["manifest_sha256"]["test"],
                            checkpoint_sha256=sha(self.root / "runs/B3/final.pt"), checkpoint_step=1500,
                            precision="BF16", resolution=[576, 1024], history_frames=0, batch=1,
                            diffusion_forward_calls=1, frames=4, scenes=2,
                            scene_equal={name: 0.25 for name in METRICS},
                            latency_median_seconds=0.1, latency_p95_seconds=0.1, peak_gpu_bytes=10,
                            by_edit_state={state: dict(frames=2, scenes=2, scene_equal=group_metrics)
                                           for state in ("edited", "unedited")})
        self.save()

    def save(self):
        write_json(self.folder / "summary.json", self.summary)
        with (self.folder / "per_image.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.records[0]))
            writer.writeheader()
            writer.writerows(self.records)

    def test_complete_artifacts(self):
        self.assertEqual(validate_checkpoint(self.root, self.checkpoint, "B3")["step"], 1500)
        self.assertEqual(validate_evaluation(self.root, "test", "B3")["frames"], 4)

    def test_complete_original_baseline(self):
        destination = self.folder.with_name("B0")
        self.folder.rename(destination)
        self.folder = destination
        self.summary.update(method="B0", checkpoint_step=None, checkpoint_sha256=None)
        self.save()
        self.assertEqual(validate_evaluation(self.root, "test", "B0")["frames"], 4)

    def test_complete_mean_gate_uses_b3_checkpoint(self):
        destination = self.root / "runs/evaluation/val/B3_mean"
        destination.parent.mkdir(parents=True)
        self.folder.rename(destination)
        self.folder = destination
        self.summary.update(method="B3_mean", split="val",
                            manifest_sha256=self.identity["manifest_sha256"]["val"])
        self.save()
        self.assertEqual(validate_evaluation(self.root, "val", "B3_mean")["frames"], 4)
        with self.assertRaisesRegex(ValueError, "validation-only"):
            validate_evaluation(self.root, "test", "B3_mean")

    def test_common_subset_is_not_complete(self):
        self.records = self.records[:2]
        self.summary["frames"] = 2
        self.summary["scenes"] = 1
        (self.folder / "images/pair2.png").unlink()
        (self.folder / "images/pair3.png").unlink()
        self.save()
        with self.assertRaisesRegex(ValueError, "Complete evaluation ID set"):
            validate_evaluation(self.root, "test", "B3")

    def test_duplicate_id_is_rejected_before_dict_conversion(self):
        self.records.append(copy.deepcopy(self.records[0]))
        self.save()
        with self.assertRaisesRegex(ValueError, "Duplicate evaluation ID"):
            validate_evaluation(self.root, "test", "B3")

    def test_wrong_checkpoint_step(self):
        self.checkpoint["step"] = 1499
        with self.assertRaisesRegex(ValueError, "final step"):
            validate_checkpoint(self.root, self.checkpoint, "B3")

    def test_wrong_checkpoint_config(self):
        self.checkpoint["config_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Checkpoint config SHA256"):
            validate_checkpoint(self.root, self.checkpoint, "B3")

    def test_empty_adapter(self):
        self.checkpoint["adapter"] = {}
        with self.assertRaisesRegex(ValueError, "adapter must be a nonempty dict"):
            validate_checkpoint(self.root, self.checkpoint, "B3")

    def test_missing_optimizer(self):
        del self.checkpoint["optimizer"]
        with self.assertRaisesRegex(ValueError, "optimizer must be present"):
            validate_checkpoint(self.root, self.checkpoint, "B3")

    def test_wrong_summary_step(self):
        self.summary["checkpoint_step"] = 10
        self.save()
        with self.assertRaisesRegex(ValueError, "final checkpoint step"):
            validate_evaluation(self.root, "test", "B3")

    def test_wrong_summary_config(self):
        self.summary["config_sha256"] = "wrong"
        self.save()
        with self.assertRaisesRegex(ValueError, "Evaluation config SHA256"):
            validate_evaluation(self.root, "test", "B3")

    def test_changed_locked_config(self):
        changed = dict(self.config, train_steps=1400)
        write_json(self.root / "config.json", changed)
        with self.assertRaisesRegex(ValueError, "Locked config SHA256"):
            locked(self.root)

    def test_changed_locked_manifest(self):
        with (self.root / "audit/test.jsonl").open("a") as stream:
            stream.write(json.dumps(self.manifest[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "Locked manifest SHA256"):
            locked(self.root)

    def test_metadata_mismatch(self):
        self.records[0]["camera"] = "CAM_BACK"
        self.save()
        with self.assertRaisesRegex(ValueError, "Camera for"):
            validate_evaluation(self.root, "test", "B3")

    def test_missing_prediction(self):
        (self.folder / "images/pair0.png").unlink()
        with self.assertRaisesRegex(ValueError, "prediction PNG ID set"):
            validate_evaluation(self.root, "test", "B3")

    def test_nonfinite_metric(self):
        self.records[0]["lpips"] = "nan"
        self.save()
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            validate_evaluation(self.root, "test", "B3")

    def test_wrong_summary_aggregation(self):
        self.summary["scene_equal"]["lpips"] = 0.5
        self.save()
        with self.assertRaisesRegex(ValueError, "differs from per-image evidence"):
            validate_evaluation(self.root, "test", "B3")

    def test_changed_checkpoint_bytes(self):
        (self.root / "runs/B3/final.pt").write_bytes(b"replacement checkpoint")
        with self.assertRaisesRegex(ValueError, "Evaluation checkpoint SHA256"):
            validate_evaluation(self.root, "test", "B3")


if __name__ == "__main__":
    unittest.main(verbosity=2)
