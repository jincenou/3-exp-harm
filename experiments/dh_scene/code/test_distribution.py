"""CPU integrity tests for persisted image and feature evidence, no model execution."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import distribution as d


class FeatureIntegrity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='distribution-integrity-', dir=d.ROOT / 'audit')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = []
        for key in ('a', 'b'):
            image = self.root / (key + '.png')
            Image.new('RGB', (1024, 576), (20, 30, 40)).save(image)
            row = self.root / (key + '.json')
            row.write_text(json.dumps({'pair_id': key}))
            self.sources.append(dict(pair_id=key, image_path=str(image), image_sha256=d.sha(image),
                                     row_path=str(row), row_sha256=d.sha(row)))
        self.identity = {'unit_test_fixture_only': True}
        self.values = np.zeros((2, 2048), dtype=np.float32)
        self.save(['a', 'b'], self.values)

    def save(self, ids, values):
        np.savez(self.root / 'features.npz', ids=np.asarray(ids), features=values)
        d.atomic_json(self.root / 'identity.json', self.identity)
        d.atomic_json(self.root / 'receipt.json', dict(status='complete', identity=self.identity,
            identity_sha256=d.digest(self.identity), sources=self.sources,
            npz_sha256=d.sha(self.root / 'features.npz')))

    def test_valid_cache_and_exact_png_input(self):
        values, _ = d.read_cache(self.root, self.identity, self.sources)
        self.assertTrue(np.array_equal(values, self.values))
        pixels = d.load_pixels(self.sources[0])
        self.assertEqual(pixels.shape, (3, 576, 1024))
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertEqual(pixels[:, 0, 0].tolist(), [20, 30, 40])

    def test_swapped_or_missing_feature_ids_rejected(self):
        self.save(['b', 'a'], self.values)
        with self.assertRaisesRegex(ValueError, 'ID order'):
            d.read_cache(self.root, self.identity, self.sources)
        self.save(['a'], self.values[:1])
        with self.assertRaisesRegex(ValueError, 'ID order'):
            d.read_cache(self.root, self.identity, self.sources)

    def test_nonfinite_features_rejected_even_with_matching_file_hash(self):
        self.values[0, 1] = np.nan
        self.save(['a', 'b'], self.values)
        with self.assertRaisesRegex(ValueError, 'Invalid feature cache'):
            d.read_cache(self.root, self.identity, self.sources)

    def test_changed_png_and_source_row_rejected(self):
        target = Path(self.sources[0]['image_path'])
        original = target.read_bytes()
        target.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Saved PNG changed'):
            d.read_cache(self.root, self.identity, self.sources)
        target.write_bytes(original)
        Path(self.sources[0]['row_path']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Source evaluation row changed'):
            d.read_cache(self.root, self.identity, self.sources)

    def test_grayscale_is_not_silently_converted(self):
        target = Path(self.sources[0]['image_path'])
        Image.new('L', (1024, 576), 20).save(target)
        self.sources[0]['image_sha256'] = d.sha(target)
        with self.assertRaisesRegex(ValueError, 'Expected RGB'):
            d.load_pixels(self.sources[0])


class ExportResume(unittest.TestCase):
    def test_missing_png_requires_reconstruction_but_corruption_fails(self):
        source = d.ROOT / 'code/evaluate_test.py'
        tree = ast.parse(source.read_text())
        definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'verify_images')
        namespace = {'sha': d.sha}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), 'exec'), namespace)
        with tempfile.TemporaryDirectory(prefix='distribution-resume-', dir=d.ROOT / 'audit') as folder:
            expected = {kind: Path(folder) / (kind + '.png') for kind in ('prediction', 'input', 'gt')}
            for path in expected.values():
                Image.new('RGB', (2, 2)).save(path)
            record = dict(images={kind: dict(path=str(path), sha256=d.sha(path)) for kind, path in expected.items()})
            verify = namespace['verify_images']
            self.assertTrue(verify(record, expected))
            original = expected['prediction'].read_bytes()
            expected['prediction'].unlink()
            self.assertFalse(verify(record, expected))
            expected['prediction'].write_bytes(original + b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum differs'):
                verify(record, expected)

    def test_negative_unbiased_kid_is_retained(self):
        protocol = {'kid': dict(subsets=100, subset_size=1000, seed=42)}
        x = np.asarray([[0., 0.], [1., 0.], [0., 2.]])
        result = d.kid_cached(x, x, protocol)
        self.assertLess(result['kid_mean'], 0)
        self.assertEqual(result['subsets'], 100)
        self.assertFalse(result['std_is_log_confidence_interval'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
