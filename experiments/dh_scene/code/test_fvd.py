"""CPU FVD mathematics/metadata contracts; never open dataset images."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import sqrtm

import fvd_metrics
from fvd_metrics import frechet, image_sources, sha
from fvd_manifest import chunks


class FVDContracts(unittest.TestCase):
    def test_matches_author_sample_covariance(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(9, 12)), rng.normal(size=(13, 12))
        cx, cy = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
        expected = np.real(np.sum((x.mean(0) - y.mean(0)) ** 2) + np.trace(cx + cy - 2 * sqrtm(cx @ cy)))
        self.assertAlmostEqual(frechet(x, y), expected, places=5)

    def test_singular_high_dimensional_identity_is_zero(self):
        x = np.random.default_rng(42).normal(size=(28, 400))
        self.assertLess(frechet(x, x), 1e-9)

    def test_constant_shift(self):
        x = np.random.default_rng(42).normal(size=(28, 400))
        self.assertAlmostEqual(frechet(x, x + 0.1), 4.0, places=8)

    def test_invalid_features_are_rejected(self):
        for x, y in ((np.ones((1, 400)), np.ones((2, 400))),
                     (np.ones((3, 2)), np.ones((3, 3))),
                     (np.full((3, 2), np.nan), np.ones((3, 2)))):
            with self.assertRaises(ValueError):
                frechet(x, y)

    def test_sequence_breaks_on_missing_frame_long_gap_or_asset_change(self):
        rows = [dict(scene='s', camera='front', source_version='v', timestamp_us=t,
                     sample_data_token=str(i)) for i, t in enumerate((0, 100000, 150000, 350000, 450000, 550000))]
        raw = {str(i): dict(prev=str(i - 1), next=str(i + 1)) for i in range(6)}
        parts = chunks(rows, raw, ['a', 'a', 'a', 'a', 'b', 'b'], ['r'] * 6)
        self.assertEqual([len(part) for part in parts], [3, 1, 2])
        raw['0']['next'] = 'missing'
        parts = chunks(rows, raw, ['a'] * 6, ['r'] * 6)
        self.assertEqual([len(part) for part in parts], [1, 2, 3])

    def image_fixture(self, root):
        (root / 'data').mkdir()
        manifest = root / 'data/test.jsonl'
        manifest.write_text(json.dumps(dict(pair_id='p0')) + '\n')
        sources = {}
        for kind, label in (('prediction', 'B0'), ('input', 'input'), ('gt', 'gt')):
            path = root / f'visuals/test/{label}/p0.png'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'synthetic hash fixture; not decoded as an image')
            sources[kind] = dict(path=str(path), sha256=sha(path))
        path = root / 'runs/evaluation/test/B0/shard_00/records/p0.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(images=sources)))
        audit = dict(methods={'B0': dict(status='passed', identity=dict(manifest_sha256=sha(manifest), shards=1),
                                        source_sha256={str(path): sha(path)})})
        return audit, path

    def test_png_sources_are_bound_to_full_core_audit(self):
        with tempfile.TemporaryDirectory(prefix='dh_fvd_contract_') as directory:
            root = Path(directory)
            audit, _ = self.image_fixture(root)
            with patch.object(fvd_metrics, 'ROOT', root):
                result = image_sources(['B0'], [dict(pair_ids=['p0'])], audit)
                self.assertEqual(set(result), {'B0', 'input', 'gt'})
                (root / 'visuals/test/B0/p0.png').write_bytes(b'changed image')
                with self.assertRaisesRegex(ValueError, 'audited inference'):
                    image_sources(['B0'], [dict(pair_ids=['p0'])], audit)

    def test_modified_core_record_cannot_redirect_images(self):
        with tempfile.TemporaryDirectory(prefix='dh_fvd_contract_') as directory:
            root = Path(directory)
            audit, path = self.image_fixture(root)
            path.write_text('{}')
            with patch.object(fvd_metrics, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'record changed'):
                    image_sources(['B0'], [dict(pair_ids=['p0'])], audit)


if __name__ == '__main__':
    unittest.main(verbosity=2)
