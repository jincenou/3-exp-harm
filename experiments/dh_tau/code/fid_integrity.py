"""Independent, CPU-only acceptance audit of the completed FID supplement.

No imports from fid_extract/fid_analyze and no model/GPU use. The evaluator
reconstructs frozen source lineage, hashes actual bytes, checks runtime batch
records, and recomputes set-level FID from complete feature matrices by an
independent cross-Gram SVD implementation. Upstream artifacts are read-only.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import time
import traceback
import uuid

import numpy as np

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
GRID = [50, 100, 175, 250, 350, 500, 750]
VARIANTS = ['gt', 'input'] + [f'tau_{t}' for t in GRID]
COUNTS = {'val': 1705, 'test': 1635}
PHYSICAL = {'val': 1699, 'test': 1623}
FID_ATOL = 1e-3
SMOKE_ATOL, SMOKE_RTOL = 1e-4, 1e-5
MANIFEST_SHA = {'val': '81f75f378022523136f8a732bcc5a2c4ff33d2fbeb0d674d77487d948e7e8fe1',
                'test': '5b3a485617803fc5b1477a177f9c97e7ae4275efb010bafe328cf936a93b33d0'}
WEIGHT_SHA = '6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2'
EXTRACT_SHA = '5bf9dc9ebf4af03ee27ed22e0ac316290e743974bb80af6e5492b02ca3d4bd42'
RUNNER_SHA = 'c6388d1710959b8e9b1f3744101820fdd0bfea92947b16109018611e67ff6c3e'
ANALYSIS_SHA = 'f9c29ea588094b7aeaeaf41c04e01005de9b0262007b3085c92ea10c8667fc32'
MAIN_PROTOCOL_SHA = '75aabbf551fc09a503ed3488839b56f7ea7c3af995cb16c467b02d1affddc7f1'
PROTOCOL_SHA = '102a2e1c77033a937bfab5f6997fd6ebf84439a8dbf1822858eb3a7339408626'
LIBRARY_SHA = {
    'feature_extractor_inceptionv3.py': '41308fd162a3571d8bf052e2dbf7b25f946daa5a74a591d1b85b76ca7ba0262f',
    'interpolate_compat_tensorflow.py': 'e90a965f0c4f6e13b9d216308ba34f8162296bf4a440d82988f453a935ccee11',
    'feature_extractor_base.py': '0ac0ac8aa4459941889e70fb0ac6dee6ad2df48da16c8b800255e0c25e6b66cd'}
METRIC_SHA = '8caf90f0969932cabc66588b919f0519a68c411c52554272840218275a1bfbb8'
HASHES = {}
ROWS = {}


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    p = Path(path)
    stat = p.stat()
    stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    key = str(p)
    if key in HASHES:
        require(HASHES[key]['stat'] == stamp, f'File changed during audit: {p}')
        return HASHES[key]['sha256']
    with p.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = p.stat()
    require(stamp == (after.st_size, after.st_mtime_ns, after.st_ctime_ns), f'File changed while hashing: {p}')
    HASHES[key] = {'stat': stamp, 'sha256': value, 'bytes': stat.st_size}
    return value


def save(path, value):
    p = Path(path)
    require(p.parent == ROOT / 'audit/fid', 'Verifier may only write audit/fid')
    temporary = p.with_name(f'.{p.name}.{uuid.uuid4().hex}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(p)


def moment(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def progress(stage, **fields):
    print(json.dumps({'stage': stage, **fields}), flush=True)


def close(left, right, label, atol=1e-12):
    require(math.isfinite(float(left)) and math.isfinite(float(right)) and abs(left - right) <= atol,
            f'{label}: {left} vs {right}, tolerance {atol}')


def gram_fid(a, b):
    """Full-set Gaussian FID, ddof=1, in float64; no epsilon or clamping."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    require(a.ndim == b.ndim == 2 and a.shape[1] == b.shape[1] and min(len(a), len(b)) > 1,
            'Invalid feature populations')
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    ca = (a - mu_a) / math.sqrt(len(a) - 1)
    cb = (b - mu_b) / math.sqrt(len(b) - 1)
    singular = np.linalg.svd(ca @ cb.T, compute_uv=False)
    answer = float(np.square(mu_a - mu_b).sum() + np.square(ca).sum() + np.square(cb).sum()
                   - 2 * singular.sum())
    require(math.isfinite(answer) and answer >= -FID_ATOL, 'Nonfinite or materially negative recomputed FID')
    return answer


def synthetic_check():
    # Four samples with exactly identity sample covariance, compared against
    # covariance 4I and mean shift (1,1): mean term2 + covariance term2 =4.
    a = math.sqrt(3/2) * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float64)
    b = 2 * a + 1
    actual = gram_fid(a, b)
    close(actual, 4, 'Analytical FID fixture')
    close(gram_fid(a, a), 0, 'Self fixture')
    close(gram_fid(a[::-1], b), actual, 'Permutation fixture')
    require(not np.allclose(a, b, atol=SMOKE_ATOL, rtol=SMOKE_RTOL), 'Smoke comparator must reject changed features')
    return {'status': 'passed', 'analytical_expected': 4, 'analytical_actual': actual,
            'self_and_permutation': 'passed', 'smoke_changed_feature_rejection': 'passed'}


def expected_sources(split, variant, manifest):
    sources = []
    output = variant.startswith('tau_')
    if output:
        tau = int(variant[4:])
        directory = ROOT / f'runs/single/{split}/{variant}'
        original = {'protocol_sha256': MAIN_PROTOCOL_SHA, 'manifest_sha256': MANIFEST_SHA[split],
                    'core_sha256': sha(ROOT / 'code/core.py'), 'scan_sha256': sha(ROOT / 'code/scan.py'),
                    'tau': tau, 'protocol': 'single_history0'}
        require(read(directory / 'identity.json') == original, f'Main image directory identity {split}/{variant}')
        sha(directory / 'identity.json')
        main_row_digest = hashlib.sha256(json.dumps(original, sort_keys=True, allow_nan=False).encode()).hexdigest()
    for i, row in enumerate(manifest):
        item = dict(id=row['exposure_id'], scene=row['scene'], camera=row['camera'],
                    sample_data_token=row['sample_data_token'], timestamp_us=row['timestamp_us'], manifest_index=i)
        if output:
            row_path = directory / 'rows' / f'{item["id"]}.json'
            result = read(row_path)
            require(all(result[k] == item[k] for k in ('id', 'scene', 'camera')) and result['tau'] == tau
                    and result['protocol'] == 'single_history0' and result['dit_calls'] == 1
                    and result['identity_sha256'] == main_row_digest, f'Main image row identity {row_path}')
            ROWS[split, tau, item['id']] = result
            image_path = directory / 'images' / f'{item["id"]}.png'
            with image_path.open('rb') as stream:
                header = stream.read(29)
            require(header[:8] == b'\x89PNG\r\n\x1a\n' and header[12:16] == b'IHDR'
                    and struct.unpack('>II', header[16:24]) == (1024, 576) and header[24:26] == b'\x08\x02',
                    f'Expected saved RGB uint8 PNG1024x576: {image_path}')
            item.update(image_path=str(image_path), image_sha256=result['image_sha256'],
                        row_path=str(row_path), row_sha256=sha(row_path))
        else:
            item.update(image_path=row['paths'][variant], image_sha256=row['files'][variant]['sha256'])
        require(sha(item['image_path']) == item['image_sha256'], f'Actual source image SHA differs: {item["image_path"]}')
        sources.append(item)
    return sources


def validate_bundle(split, variant, manifest, protocol, selection_sha, environment, limit=None):
    scope = 'formal' if limit is None else 'smoke'
    directory = ROOT / 'runs/fid' / ('features' if limit is None else 'smoke') / split
    name = variant if limit is None else f'{variant}_n{limit}'
    npz_path, metadata_path = directory / f'{name}.npz', directory / f'{name}.json'
    meta = read(metadata_path)
    rows = manifest if limit is None else manifest[:limit]
    sources = expected_sources(split, variant, rows)
    n = len(rows)
    identity = dict(schema_version=1, scope=scope, split=split, variant=variant, limit=limit,
                    protocol_sha256=PROTOCOL_SHA, main_protocol_sha256=MAIN_PROTOCOL_SHA,
                    manifest_sha256=MANIFEST_SHA[split], extractor_code_sha256=EXTRACT_SHA,
                    runner_sha256=RUNNER_SHA, weights_sha256=WEIGHT_SHA,
                    feature_extractor='inception-v3-compat', feature_library_version='0.4.0',
                    library_sources=LIBRARY_SHA, runtime_packages=environment,
                    source_lineage_sha256=digest(sources), feature_dim=2048, input_dtype='uint8',
                    feature_dtype='float32', batch_size=32, device_kind='cuda', tf32=False, autocast=False,
                    fid_selection_sha256=selection_sha if split == 'test' and limit is None else None,
                    ordering='frozen manifest line order, duplicates retain pair weights')
    require(meta['identity'] == identity and meta['identity_sha256'] == digest(identity), f'Feature identity: {split}/{name}')
    require(meta['status'] == 'complete' and meta['scope'] == scope and meta['split'] == split
            and meta['variant'] == variant and meta['sources'] == sources, f'Feature lineage/status {split}/{name}')
    require(meta['npz_sha256'] == sha(npz_path), f'Actual NPZ SHA {split}/{name}')
    with np.load(npz_path, allow_pickle=False) as archive:
        require(set(archive.files) == {'ids', 'scenes', 'features'}, 'Unexpected NPZ fields')
        ids, scenes, features = archive['ids'], archive['scenes'], archive['features']
        require(ids.ndim == scenes.ndim == 1 and ids.dtype.kind == scenes.dtype.kind == 'U', 'Invalid ID/scene arrays')
        require(ids.tolist() == [r['exposure_id'] for r in rows]
                and scenes.tolist() == [r['scene'] for r in rows], f'Feature row order differs {split}/{name}')
    require(features.dtype == np.dtype('float32') and features.shape == (n, 2048)
            and np.isfinite(features).all(), f'Actual feature shape/dtype/finiteness {split}/{name}')
    require(meta['feature_shape'] == [n, 2048] and meta['feature_dtype'] == 'float32' and meta['finite'] is True
            and meta['samples'] == n and meta['protocol_default_batch_size'] == 32
            and meta['batch_size_matches_protocol'] is True, f'Feature metadata {split}/{name}')
    require(meta['scene_counts'] == dict(Counter(r['scene'] for r in rows))
            and meta['unique_physical_exposures'] == len({r['sample_data_token'] for r in rows})
            and meta['unique_source_image_hashes'] == len({s['image_sha256'] for s in sources}), 'Duplicate weight accounting')
    runtime = meta['runtime']
    require(runtime['device'] == 'cuda' and runtime['model_parameters_dtype'] == 'torch.float32', 'Actual FP32 GPU model')
    for k in ('model_training', 'requires_grad', 'tf32_matmul', 'tf32_cudnn', 'autocast', 'cudnn_benchmark'):
        require(runtime[k] is False, f'Unexpected runtime {k}')
    require(runtime['cudnn_deterministic'] is True and runtime['seconds'] > 0
            and runtime['peak_allocated_bytes'] > 0 and runtime['gpu_uuid'], 'Missing actual runtime record')
    require(runtime['environment']['packages'] == environment and runtime['environment']['library_sources'] == LIBRARY_SHA
            and runtime['environment']['pillow_runtime'] == '11.1.0', 'Actual preprocessing environment')
    expected_batches = [dict(first_manifest_index=i, samples=min(32, n-i), input_dtype='torch.uint8',
                            input_shape=[min(32, n-i), 3, 576, 1024], output_dtype='torch.float32',
                            output_shape=[min(32, n-i), 2048], finite=True, autocast_enabled=False)
                        for i in range(0, n, 32)]
    require(runtime['batches'] == expected_batches, f'Actual batch coverage / tail {split}/{name}')
    close(runtime['feature_min'], float(features.min()), 'Feature minimum', 0)
    close(runtime['feature_max'], float(features.max()), 'Feature maximum', 0)
    close(runtime['feature_mean'], float(features.mean(dtype=np.float64)), 'Feature mean', 0)
    record = {'split': split, 'variant': variant, 'scope': scope, 'samples': n, 'feature_shape': [n, 2048],
              'feature_dtype': 'float32', 'finite': True, 'npz_sha256': sha(npz_path),
              'sidecar_sha256': sha(metadata_path), 'identity_sha256': digest(identity),
              'source_lineage_sha256': digest(sources), 'batch_count': len(expected_batches),
              'tail_samples': expected_batches[-1]['samples'], 'created_at_utc': meta['created_at_utc'],
              'scene_counts': meta['scene_counts'], 'unique_physical_exposures': meta['unique_physical_exposures'],
              'gpu_uuid': runtime['gpu_uuid']}
    return features, meta, record


def check_numerical(value):
    require(value['status'] == 'passed' and value['tolerance_fid_units'] == FID_ATOL
            and value['statistical_bias_removed'] is False, 'Recorded numerical validation status')
    require(abs(value['self_images_raw_fid']) <= FID_ATOL, 'Self-image FID tolerance')
    require(value['independent_mean_max_error'] <= 1e-10 and value['independent_covariance_max_error'] <= 1e-10,
            'Recorded independent covariance agreement')
    require(len(value['comparisons']) == 4, 'Missing numerical comparisons')
    for row in value['comparisons']:
        close(row['absolute_error'], abs(row['left_raw'] - row['right_raw']), 'Comparison error accounting')
        require(row['atol'] == FID_ATOL and row['absolute_error'] <= FID_ATOL, 'Numerical comparison failed')
    for key in ('self_images_diagnostics', 'smallest_scene_standard_diagnostics'):
        require(value[key]['epsilon_added'] == 0 and value[key]['materially_negative_real_eigenvalues'] == 0,
                f'Unexpected epsilon or materially negative eigenvalues: {key}')


def csv_matches(path, expected):
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(expected), f'CSV coverage {path}')
    for actual, reference in zip(rows, expected):
        for key, value in reference.items():
            require(key in actual, f'CSV missing column {key}')
            cell = actual[key]
            if value is None:
                require(cell == '', f'CSV null {key}')
            elif isinstance(value, (dict, list)):
                # Writer uses JSON for structured cells.
                require(json.loads(cell) == value, f'CSV structured field {key}')
            elif isinstance(value, bool):
                require(cell == str(value), f'CSV boolean {key}')
            elif isinstance(value, (float, int)):
                close(float(cell), float(value), f'CSV numeric {key}', 1e-12)
            else:
                require(cell == str(value), f'CSV string {key}')
    sha(path)


def run_audit(report):
    require(read(ROOT / 'runs/fid/queue.json')['stage'] == 'complete', 'FID queue incomplete')
    summary = read(ROOT / 'reports/fid/summary.json')
    require(summary['status'] == 'complete', 'FID report incomplete')
    require(sha(ROOT / 'audit/fid/protocol.json') == PROTOCOL_SHA
            and sha(ROOT / 'audit/protocol.json') == MAIN_PROTOCOL_SHA, 'Frozen protocol hashes changed')
    protocol = read(ROOT / 'audit/fid/protocol.json')
    require(protocol['grid'] == GRID and protocol['sample_counts'] == COUNTS
            and protocol['unique_physical_exposures'] == PHYSICAL and protocol['batch_size'] == 32, 'Protocol coverage')
    require(protocol['weights_sha256'] == WEIGHT_SHA and sha(protocol['weights_path']) == WEIGHT_SHA, 'FID weights changed')
    for file, expected in [('code/fid_extract.py', EXTRACT_SHA), ('fid_run.sh', RUNNER_SHA), ('code/fid_analyze.py', ANALYSIS_SHA)]:
        require(sha(ROOT / file) == expected, f'Frozen implementation changed: {file}')
    package = Path(importlib.util.find_spec('torch_fidelity').origin).parent
    for file, expected in LIBRARY_SHA.items():
        require(sha(package / file) == expected, f'Feature implementation changed {file}')
    require(sha(package / 'metric_fid.py') == METRIC_SHA, 'Standard FID implementation changed')
    environment = {n: importlib.metadata.version(n) for n in ('torch', 'torchvision', 'torch-fidelity', 'numpy', 'Pillow')}
    require(environment['torch-fidelity'] == '0.4.0' and environment['Pillow'] == '11.1.0'
            and environment['numpy'] == '1.26.4', 'Incorrect verification environment')
    report['environment'] = environment
    report['synthetic_implementation_check'] = synthetic_check()
    selection = read(ROOT / 'audit/fid/selection.json')
    selection_sha = sha(ROOT / 'audit/fid/selection.json')
    require(selection['status'] == 'locked' and selection['candidate_grid'] == GRID
            and selection['protocol_sha256'] == selection['fid_protocol_sha256'] == PROTOCOL_SHA
            and selection['selection_metric'] == 'val_pooled_fid' and selection['numerical_validation_status'] == 'passed',
            'Invalid FID selection')
    manifests, features, metadata, bundles = {}, {}, {}, {}
    for split in COUNTS:
        manifest_path = ROOT / f'audit/{split}.jsonl'
        require(sha(manifest_path) == MANIFEST_SHA[split] == protocol['manifests'][split], 'Frozen manifest changed')
        rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
        require(len(rows) == COUNTS[split] and len({r['exposure_id'] for r in rows}) == len(rows)
                and len({r['sample_data_token'] for r in rows}) == PHYSICAL[split], 'Frozen pair/physical coverage')
        manifests[split] = rows
        directory = ROOT / f'runs/fid/features/{split}'
        require({p.name for p in directory.glob('*.npz')} == {v + '.npz' for v in VARIANTS}
                and {p.name for p in directory.glob('*.json')} == {v + '.json' for v in VARIANTS}, 'Formal feature inventory differs')
        for variant in VARIANTS:
            data, meta, bundle = validate_bundle(split, variant, rows, protocol, selection_sha, environment)
            features[split, variant], metadata[split, variant], bundles[split, variant] = data, meta, bundle
            report.setdefault('formal_bundles', []).append(bundle)
            progress('feature_verified', split=split, variant=variant, samples=len(rows))
    report['source_image_checks'] = 'Actual bytes hashed for every source; main output RGB8 PNG1024x576 IHDR and row identities verified'
    report['smoke_comparisons'] = []
    for variant in ('gt', 'tau_250'):
        smoke, _, evidence = validate_bundle('val', variant, manifests['val'], protocol, selection_sha, environment, limit=8)
        formal = features['val', variant][:8]
        error = np.abs(smoke.astype(np.float64) - formal.astype(np.float64))
        tolerance = SMOKE_ATOL + SMOKE_RTOL * np.abs(formal.astype(np.float64))
        comparison = dict(variant=variant, samples=8, elements=8*2048, smoke_actual_batch=8, formal_actual_batch=32,
                          atol=SMOKE_ATOL, rtol=SMOKE_RTOL, max_abs_error=float(error.max()),
                          mean_abs_error=float(error.mean()), max_tolerance_ratio=float((error/tolerance).max()),
                          exceeding_tolerance_elements=int((error > tolerance).sum()),
                          passed=bool(np.allclose(smoke, formal, atol=SMOKE_ATOL, rtol=SMOKE_RTOL)), smoke_bundle=evidence)
        report['smoke_comparisons'].append(comparison)
        require(comparison['passed'], f'Actual smoke/formal feature difference exceeds predeclared tolerance: {variant}')
    lock_time = moment(selection['locked_at_utc'])
    require(all(moment(metadata['val', v]['created_at_utc']) <= lock_time for v in VARIANTS), 'Val features finished after FID lock')
    require(all(moment(metadata['test', v]['created_at_utc']) > lock_time for v in VARIANTS), 'Test feature finish precedes FID lock')
    report['val_to_test_lock'] = {'status': 'passed', 'selection_sha256': selection_sha, 'locked_at_utc': selection['locked_at_utc'],
        'last_val_feature_completed_at_utc': max(metadata['val', v]['created_at_utc'] for v in VARIANTS),
        'first_test_feature_completed_at_utc': min(metadata['test', v]['created_at_utc'] for v in VARIANTS),
        'all_nine_test_identities_reference_same_lock': True,
        'evidence_scope': 'Frozen extractor requires valid existing lock before source planning/inference; all test identities bind its exact SHA. Recorded timestamps are feature completion times, not separately recorded start times.'}
    caches = {}
    report['independent_pooled_recomputations'] = []
    recomputed = {}
    scene_recomputed = {}
    for split in COUNTS:
        cache_path = ROOT / f'runs/fid/analysis_cache/{split}.json'
        cache = read(cache_path); sha(cache_path)
        identity = cache['identity']
        require(cache['status'] == 'complete' and cache['identity_sha256'] == digest(identity)
                and identity['split'] == split and identity['fid_protocol_sha256'] == PROTOCOL_SHA
                and identity['manifest_sha256'] == MANIFEST_SHA[split], 'Analysis cache identity')
        require(identity['feature_files'] == {v: {k: bundles[split, v][k]
                    for k in ('npz_sha256', 'sidecar_sha256', 'identity_sha256')} for v in VARIANTS}, 'Analysis source feature bindings')
        implementation = identity['implementation']
        require(implementation['analysis_sha256'] == ANALYSIS_SHA and implementation['standard_metric_sha256'] == METRIC_SHA
                and implementation['standard_metric_file'] == str(package / 'metric_fid.py')
                and implementation['mean_covariance_dtype'] == 'float64' and implementation['covariance_ddof'] == 1
                and implementation['epsilon_added'] == 0 and implementation['numerical_atol'] == FID_ATOL
                and implementation['pooled_method'] == 'torch_fidelity.metric_fid.fid_statistics_to_metric'
                and implementation['per_scene_method'] == 'cross_Gram_SVD_nuclear_norm_equivalent', 'Analysis numerical implementation')
        check_numerical(cache['numerical_validation'])
        require(summary['numerical_validation'][split] == cache['numerical_validation']
                and summary['identity'][split] == identity, 'Summary analysis identity/numerical mismatch')
        require(len(cache['curves']) == 8 and {r['variant'] for r in cache['curves']} == set(VARIANTS) - {'gt'}, 'Candidate FID coverage')
        counts = Counter(r['scene'] for r in manifests[split])
        require(len(cache['per_scene']) == len(counts)*8
                and {(r['scene'],r['variant']) for r in cache['per_scene']} == {(s,v) for s in counts for v in VARIANTS if v!='gt'},
                'Per-scene candidate coverage')
        for curve in cache['curves']:
            variant = curve['variant']
            require(curve['split'] == split and curve['n'] == COUNTS[split] and curve['dimensions'] == 2048
                    and curve['aggregation'] == 'pooled' and curve['epsilon_added'] == 0
                    and curve['method'] == 'torch_fidelity_standard_0.4.0'
                    and curve['materially_negative_real_eigenvalues'] == 0, 'Candidate FID population/numerics')
            actual = gram_fid(features[split, variant], features[split, 'gt'])
            item = dict(split=split, variant=variant, n=COUNTS[split], reported_raw_fid=curve['raw_fid'],
                        independently_recomputed_raw_fid=actual, absolute_error=abs(actual-curve['raw_fid']),
                        atol=FID_ATOL, method='independent_float64_full_set_cross_Gram_SVD_ddof1_no_epsilon')
            report['independent_pooled_recomputations'].append(item)
            close(actual, curve['raw_fid'], f'Independent pooled FID {split}/{variant}', FID_ATOL)
            close(curve['fid'], max(0, curve['raw_fid']), 'Candidate raw/clamped FID')
            recomputed[split, variant] = actual
            progress('pooled_fid_verified', split=split, variant=variant, absolute_error=item['absolute_error'])
        for entry in cache['per_scene']:
            scene, variant = entry['scene'], entry['variant']
            require(entry['n'] == counts[scene] and entry['aggregation'] == 'per_scene_auxiliary'
                    and entry['dimensions'] == 2048, 'Auxiliary per-scene population')
            ix = [i for i, row in enumerate(manifests[split]) if row['scene'] == scene]
            actual = gram_fid(features[split, variant][ix], features[split, 'gt'][ix])
            close(actual, entry['raw_fid'], f'Independent per-scene FID {split}/{scene}/{variant}', FID_ATOL)
            scene_recomputed[split, scene, variant] = actual
        caches[split] = cache
    require(selection['validation_identity_sha256'] == caches['val']['identity_sha256'], 'Selection val cache binding')
    candidate_curves = [r for r in caches['val']['curves'] if r['tau'] is not None]
    require(selection['validation_curves'] == [{k:r[k] for k in ('tau','fid','raw_fid','n')} for r in candidate_curves]
            and selection['selected_tau'] == min(candidate_curves, key=lambda r:(r['fid'],r['tau']))['tau'], 'Validation selection arithmetic')
    require(summary['selection'] == selection and summary['curves'] == caches['val']['curves'] + caches['test']['curves'], 'Summary candidate/selection equality')
    audit_policies(report, summary, selection, features, manifests['test'], recomputed, scene_recomputed)
    require(summary['per_scene'][:64] == caches['val']['per_scene'] + caches['test']['per_scene']
            and len(summary['per_scene']) == 88, 'Summary scene coverage')
    require(summary['fid_aggregation'] == 'pooled samples, not scene-macro'
            and summary['paired_metrics_aggregation'] == 'scene_equal', 'Aggregation contract')
    for key, path in [('fid_selection_sha256','audit/fid/selection.json'),('lpips_selection_sha256','audit/selection.json'),
                      ('lpips_choices_sha256','reports/test_frame_choices_and_regret.csv')]:
        require(summary['identity'][key] == sha(ROOT / path), f'Summary dependency {key}')
    required = {'curves.csv','per_scene.csv','test_policies.csv','tau_fid_curves.png','tau_fid_curves.pdf','FID补充报告.md'}
    require(required <= set(summary['artifacts']), 'Required report artifacts absent')
    for name, expected in summary['artifacts'].items():
        require(Path(name).name == name, 'Unsafe report artifact path')
        path = ROOT / 'reports/fid' / name
        require(path.stat().st_size > 0 and sha(path) == expected, f'Report artifact missing/changed {name}')
    for filename, key in [('curves.csv','curves'),('per_scene.csv','per_scene'),('test_policies.csv','test_policies')]:
        csv_matches(ROOT / 'reports/fid' / filename, summary[key])
    sha(ROOT / 'reports/fid/summary.json')
    report['report_artifacts'] = summary['artifacts']
    report['summary_sha256'] = sha(ROOT / 'reports/fid/summary.json')
    report['scope'] = {'formal_feature_bundles':18, 'formal_feature_rows':9*sum(COUNTS.values()),
                       'independent_candidate_pooled_fid_recomputations':16,
                       'independent_test_policy_fid_checks':6,
                       'independent_per_scene_fid_checks':88,
                       'smoke_comparisons':2, 'duplicate_pair_weights':'preserved',
                       'diffusion_inference_performed':False, 'GPU_used_by_verifier':False}
    report['limitations'] = ['Numerical agreement does not remove finite-sample bias or dependence among frames.',
        'FID is evaluated on complete selected populations; LPIPS frame-oracle-set FID is not a FID oracle.',
        'Actual GPU runtime metadata and source identities are checked; this CPU audit does not rerun Inception.']


def audit_policies(report, summary, selection, features, rows, recomputed, scene_recomputed):
    lpips = read(ROOT / 'audit/selection.json')
    require(selection['original_lpips_selection_sha256'] == sha(ROOT / 'audit/selection.json')
            and selection['original_lpips_global_tau'] == lpips['global_tau'], 'Original LPIPS policy altered')
    with (ROOT / 'reports/test_frame_choices_and_regret.csv').open(newline='') as stream:
        choices_list = list(csv.DictReader(stream))
    choices = {r['id']:r for r in choices_list}
    ids = [r['exposure_id'] for r in rows]
    require(len(choices_list) == len(choices) == len(ids) and set(choices) == set(ids), 'Original per-frame choice coverage')
    for key in ids:
        actual = min(GRID, key=lambda t:(ROWS['test',t,key]['lpips'],t))
        require(int(choices[key]['oracle_tau']) == actual, 'Original LPIPS frame oracle inconsistent with raw rows')
    maps = {'input':None, 'default_250':[250]*len(ids), 'lpips_global':[lpips['global_tau']]*len(ids),
            'lpips_group':[lpips['gt_quality_diagnostic']['tau_by_group'][choices[k]['offline_gt_quality_group']] for k in ids],
            'lpips_frame_oracle':[int(choices[k]['oracle_tau']) for k in ids],
            'fid_val_fixed':[selection['selected_tau']]*len(ids)}
    require(len(summary['test_policies']) == 6 and {r['policy'] for r in summary['test_policies']} == set(maps), 'Policy coverage')
    counts = Counter(r['scene'] for r in rows)
    report['policy_checks'] = []
    for policy in summary['test_policies']:
        name = policy['policy']; taus = maps[name]
        require(policy['n'] == len(ids) and policy['aggregation'] == 'pooled' and policy['dimensions'] == 2048
                and policy['lpips_aggregation'] == 'scene_equal', 'Policy population/aggregation')
        require(policy['selected_taus'] == (dict(Counter(map(str, taus))) if taus else {})
                and policy['selection_ids_and_taus_sha256'] == (digest(list(zip(ids, taus))) if taus else None), 'Policy selected identities')
        require(policy['inference_known'] == (name not in ('lpips_group','lpips_frame_oracle')), 'GT policy availability')
        variant = 'input' if taus is None else f'tau_{taus[0]}' if len(set(taus)) == 1 else None
        matrix = features['test', variant] if variant else np.stack([features['test', f'tau_{tau}'][i] for i,tau in enumerate(taus)])
        actual = recomputed['test', variant] if variant else gram_fid(matrix, features['test','gt'])
        close(actual, policy['raw_fid'], f'Independent pooled policy FID {name}', FID_ATOL)
        close(policy['fid'], max(0, policy['raw_fid']), f'Policy raw/clamped FID {name}')
        selected_rows = [ROWS['test',250 if taus is None else taus[i],key] for i,key in enumerate(ids)]
        for metric in ('lpips','psnr','ssim'):
            field = f'input_{metric}' if taus is None else metric
            expected = float(np.mean([np.mean([r[field] for r in selected_rows if r['scene']==s]) for s in sorted(counts)]))
            close(policy[metric], expected, f'Policy scene-equal {name}/{metric}')
        per_scene = [r for r in summary['per_scene'] if r['variant']=='policy:'+name]
        require(len(per_scene) == len(counts) and {r['scene'] for r in per_scene} == set(counts), 'Policy scene coverage')
        for entry in per_scene:
            scene = entry['scene']
            require(entry['n'] == counts[scene] and entry['aggregation'] == 'per_scene_auxiliary'
                    and entry['split']=='test' and entry['dimensions']==2048, 'Policy per-scene population')
            ix = [i for i,r in enumerate(rows) if r['scene']==scene]
            scene_value = scene_recomputed['test',scene,variant] if variant else gram_fid(matrix[ix],features['test','gt'][ix])
            close(scene_value, entry['raw_fid'], f'Policy per-scene FID {name}/{scene}', FID_ATOL)
        report['policy_checks'].append(dict(policy=name,n=len(ids),reported_raw_fid=policy['raw_fid'],
            recomputed_pooled_raw_fid=actual,absolute_error=abs(actual-policy['raw_fid']),atol=FID_ATOL,
            population_method='complete selected feature matrix; never per-frame FID averaging',
            selected_taus=policy['selected_taus'],lpips_psnr_ssim_scene_equal_verified=True))
    report['selected_fid_tau'] = selection['selected_tau']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true', help='Only analytical helper fixtures; no acceptance claim')
    args = parser.parse_args()
    if args.self_test:
        value = synthetic_check()
        save(ROOT / 'audit/fid/integrity_self_test.json', value)
        print(json.dumps(value), flush=True)
        return
    started = time.monotonic()
    result = dict(schema_version=1,status='running',started_at_utc=datetime.now(timezone.utc).isoformat(),
                  verifier_sha256=sha(__file__),runner_sha256=sha(ROOT / 'fid_verify.sh'))
    destination = ROOT / 'audit/fid/final_integrity.json'
    save(destination,result)
    try:
        run_audit(result)
        # Check already-hashed artifacts did not change while the long audit ran.
        for path in list(HASHES):
            sha(path)
        inventory = {path:{k:v for k,v in item.items() if k!='stat'} for path,item in sorted(HASHES.items())}
        inventory_path = ROOT / 'audit/fid/integrity_inventory.json'
        save(inventory_path,inventory)
        result.update(status='passed',hashed_artifacts=len(inventory),
                      hashed_bytes=sum(item['bytes'] for item in inventory.values()),
                      inventory_sha256=hashlib.sha256(inventory_path.read_bytes()).hexdigest())
    except Exception as error:
        result.update(status='failed',error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        result.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-started)
        save(destination,result)
        progress('final_integrity',status=result['status'],output=str(destination),seconds=result['seconds'])


if __name__ == '__main__':
    main()
