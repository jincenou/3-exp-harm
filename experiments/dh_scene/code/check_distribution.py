"""Validation-only distribution plumbing and direct official extractor checks."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

import distribution as d


def main():
    root = d.ROOT
    protocol_path = root / 'configs/distribution.json'
    protocol = d.load_protocol(protocol_path)
    manifest_path = root / 'audit/distribution_engineering/manifest.jsonl'
    manifest = d.read_rows(manifest_path)
    assert len(manifest) == 8
    variants = ['dist_new_U', 'dist_new_routed', 'input', 'gt']
    began = time.monotonic()
    for label in variants:
        for shard in range(4):
            args = argparse.Namespace(manifest=manifest_path, split='engineering', label=label,
                shard=shard, shards=4, protocol=protocol_path, freeze=None, device='cuda', source_label='dist_new_U')
            d.extract(args)
    features = {}
    extractor = FeatureExtractorInceptionV3('inception-v3-compat', ['2048'],
        feature_extractor_weights_path=protocol['weights_path'], feature_extractor_internal_dtype='float32')
    extractor.cuda().eval().requires_grad_(False)
    errors = []
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        for label in variants:
            by_index = {}
            for shard in range(4):
                directory = d.cache_directory('engineering', label, shard)
                receipt = d.read(directory / 'receipt.json')
                sources = receipt['sources']
                values, _ = d.read_cache(directory, receipt['identity'], sources)
                # Direct installed official constructor/forward, independent of the extraction loop.
                batch = torch.from_numpy(np.stack([d.load_pixels(source) for source in sources])).cuda()
                direct = extractor(batch)[0].cpu().numpy()
                error = float(np.max(np.abs(values - direct)))
                assert error == 0, (label, shard, error)
                errors.append(dict(label=label, shard=shard, max_absolute_feature_difference=error))
                by_index.update({source['manifest_index']: vector for source, vector in zip(sources, values)})
            assert sorted(by_index) == list(range(8))
            features[label] = np.stack([by_index[index] for index in range(8)])
    del extractor
    torch.cuda.empty_cache()
    parity = d.verify_kid_parity(features['dist_new_U'], features['gt'], protocol)
    # Engineering-only aggregate exercises full four-shard metadata and PNG lineage.
    aggregate_args = argparse.Namespace(manifest=manifest_path, split='engineering',
        labels=['dist_new_U', 'dist_new_routed'], shards=4, protocol=protocol_path,
        freeze=None, source_label='dist_new_U', device='cuda',
        out=root / 'reports/distribution/engineering')
    d.aggregate(aggregate_args)
    receipt = dict(status='passed', validation_only=True, test_pixels_accessed=False,
        samples=8, variants=variants, shards=4, feature_shape=[8, 2048],
        official_extractor_max_absolute_error=max(item['max_absolute_feature_difference'] for item in errors),
        feature_comparisons=errors, actual_feature_kid_official_parity=parity,
        aggregate_status=d.read(aggregate_args.out / 'audit.json')['status'],
        protocol_sha256=d.sha(protocol_path), distribution_sha256=d.sha(root / 'code/distribution.py'),
        checker_sha256=d.sha(__file__), environment=d.runtime_identity(),
        seconds=time.monotonic() - began,
        scope='Engineering values are not formal test FID/KID results; all 8 samples are validation witnesses.')
    d.atomic_json(root / 'audit/distribution_engineering/inception.json', receipt)
    print(json.dumps(dict(status='passed', feature_max_error=receipt['official_extractor_max_absolute_error'],
                         kid_errors=parity['errors'], seconds=receipt['seconds'])), flush=True)


if __name__ == '__main__':
    main()
