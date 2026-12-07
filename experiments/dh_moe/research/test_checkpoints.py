"""Regression checks for interruption between terminal latest and final saves."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from checkpoints import ensure_final
from provenance import sha
from test_provenance import make_root


class FinalCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoint = make_root(self.root)['checkpoint']
        self.checkpoint['adapter'] = {'weight': torch.tensor([[1.0, 2.0]])}
        self.folder = self.root / 'runs/B3'
        self.latest = self.folder / 'latest.pt'
        self.final = self.folder / 'final.pt'
        torch.save(self.checkpoint, self.latest)

    def recover(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return ensure_final(self.root, 'B3')

    def test_missing_terminal_final_restored_exactly(self):
        self.assertEqual(self.recover(), self.final)
        self.assertEqual(sha(self.final), sha(self.latest))
        restored = torch.load(self.final, map_location='cpu', weights_only=False)
        self.assertTrue(torch.equal(restored['adapter']['weight'], self.checkpoint['adapter']['weight']))
        event = json.loads((self.folder / 'final_recovery.json').read_text())
        self.assertEqual(event['step'], 1500)
        self.assertEqual(event['source_sha256'], event['final_sha256'])

    def test_truncated_final_restored(self):
        self.final.write_bytes(self.latest.read_bytes()[:100])
        self.recover()
        self.assertEqual(sha(self.final), sha(self.latest))

    def test_preterminal_latest_cannot_be_promoted(self):
        self.checkpoint['step'] = 1499
        torch.save(self.checkpoint, self.latest)
        with self.assertRaisesRegex(ValueError, 'final step'):
            self.recover()
        self.assertFalse(self.final.exists())

    def test_valid_final_is_unchanged(self):
        torch.save(self.checkpoint, self.final)
        original = self.final.read_bytes()
        self.recover()
        self.assertEqual(self.final.read_bytes(), original)
        self.assertFalse((self.folder / 'final_recovery.json').exists())

    def test_different_identity_is_rejected(self):
        self.checkpoint['method'] = 'B2'
        torch.save(self.checkpoint, self.final)
        original = self.final.read_bytes()
        with self.assertRaisesRegex(ValueError, 'Checkpoint method'):
            self.recover()
        self.assertEqual(self.final.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
