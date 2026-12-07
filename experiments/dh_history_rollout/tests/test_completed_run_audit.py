"""Read-only audit negative cases; synthetic journals and causal histories."""
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

import verify_completed_run as audit


class CompletedRunAuditTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"sequence_id": "synthetic", "paths": {"input": f"input{i}", "gt": f"gt{i}"}}
                     for i in range(18)]

    def test_source_role_recent_first_and_restart_burn_in(self):
        self.assertEqual(audit.expected_history("A2", self.rows, 4, 0, [], []), ["input3", "input2", "input1", "input0"])
        self.assertEqual(audit.expected_history("A1", self.rows, 4, 0, [], []), ["gt3", "gt2", "gt1", "gt0"])
        self.assertEqual(audit.expected_history("A0", self.rows, 8, 0, [], []), [])
        self.assertEqual(audit.expected_history("restart", self.rows, 12, 9, ["r9", "r10", "r11"], []), [])
        self.assertEqual(audit.expected_history("restart", self.rows, 13, 9, ["r9", "r10", "r11", "r12"], []),
                         ["r12", "r11", "r10", "r9"])

    def test_perturbed_source_exits_after_four_feedback_steps(self):
        initial = ["old2", "old3", "old4", "perturbed_old5"]
        for generated_count in range(5):
            generated = [f"self{i}" for i in range(generated_count)]
            history = audit.expected_history("perturb", self.rows, 6+generated_count, 6, generated, initial)
            self.assertEqual(len(history), 4)
            self.assertEqual("perturbed_old5" in history, generated_count < 4)
        self.assertEqual(history, ["self3", "self2", "self1", "self0"])

    def test_incomplete_journal_rejected_without_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            raw = b'{"position": 0}\n{"position":'
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "Uncommitted"):
                audit.read_jsonl(path)
            self.assertEqual(path.read_bytes(), raw)

    def test_wrong_hash_rejected_and_changed_file_not_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value"
            path.write_bytes(b"first")
            hashes = audit.Hashes()
            first = hashes.sha(path)
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                hashes.sha(path, "0" * 64)
            path.write_bytes(b"changed-content")
            self.assertNotEqual(hashes.sha(path), first)
            self.assertEqual(hashes.sha(path), hashlib.sha256(b"changed-content").hexdigest())

    def test_registered_long_forward_count(self):
        protocol = json.loads((audit.ROOT / "configs/protocol_v1.json").read_text())
        total = 0
        for n in [231, 229, 235, 235]:
            rows = [{"sequence_id": "synthetic"} for _ in range(n)]
            total += 4 * sum(audit.positions(rows, protocol, branch)[1] -
                             audit.positions(rows, protocol, branch)[0] for branch in audit.BRANCHES)
        self.assertEqual(total, 19052)

    def test_failed_queue_writes_failed_status_without_touching_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queue, result, status = root/"queue.json", root/"result.json", root/"status.json"
            queue.write_text(json.dumps({"status": "incomplete", "jobs": [{"status": "failed"}]}))
            process = subprocess.run([sys.executable, str(audit.ROOT/"scripts/verify_completed_run.py"),
                "--wait", "--queue", str(queue), "--output", str(result), "--status", str(status)],
                capture_output=True, text=True, timeout=15)
            self.assertEqual(process.returncode, 1)
            evidence = json.loads(result.read_text())
            self.assertEqual(evidence["status"], "failed")
            self.assertIn("Execution queue failed", evidence["error"])
            self.assertEqual(json.loads(status.read_text()), evidence)
            self.assertNotIn("inference", evidence)  # Failed before reading predictions.


if __name__ == "__main__":
    unittest.main()
