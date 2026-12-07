"""Strict saved-PNG Inception features and pooled FID/KID; no diffusion inference."""
import argparse
import collections
import csv
import fcntl
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

# Limit CPU statistics before importing NumPy/BLAS. GPU extraction uses FP32.
for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '4'

import numpy as np
from PIL import Image

ROOT = Path('/mnt/ojc/workplace2/dh_scene')
META = ('pair_id', 'scene', 'log', 'camera', 'exposure_key', 'edited', 'source_version')
METHOD_KEYS = ('config_sha256', 'checkpoint_sha256', 'bank_sha256', 'router_sha256',
               'assignments_sha256', 'mode', 'expert', 'evaluator_sha256',
               'implementation_sha256', 'image_protocol_sha256')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    result = list(map(json.loads, Path(path).read_text().splitlines()))
    require(result and len({row['pair_id'] for row in result}) == len(result), 'Empty or duplicate manifest IDs')
    return result


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)


def load_protocol(path):
    value = read(path)
    require(value['schema'] == 1 and value['status'] == 'protocol_locked_before_test_generation', 'Metric protocol not frozen')
    require(value['feature_extractor'] == 'inception-v3-compat' and value['feature_dim'] == 2048
            and value['feature_library_version'] == '0.4.0' and value['internal_dtype'] == 'float32', 'Unexpected Inception protocol')
    require(value['image_export']['shape_hwc'] == [576, 1024, 3]
            and value['image_export']['format'] == 'PNG' and value['image_export']['color'] == 'RGB'
            and value['image_export']['dtype'] == 'uint8' and value['image_export']['lossless'], 'Unexpected saved image protocol')
    require(value['precision'] == dict(feature_storage='float32', autocast=False, tf32=False,
                                      statistics='float64', covariance_ddof=1), 'Unexpected metric precision')
    kid = value['kid']
    require(kid['degree'] == 3 and kid['gamma'] is None and kid['coef0'] == 1
            and kid['subsets'] == 100 and kid['subset_size'] == 1000 and kid['seed'] == 42, 'KID settings changed')
    require(value['fid']['covariance_regularization'] == 0, 'Covariance regularization is not part of this protocol')
    require(sha(value['weights_path']) == value['weights_sha256'], 'Inception checkpoint SHA differs')
    return value


def runtime_identity():
    import torch
    import torch_fidelity
    require(torch_fidelity.__version__ == '0.4.0', 'Use the installed torch-fidelity 0.4.0')
    names = ('feature_extractor_inceptionv3', 'interpolate_compat_tensorflow',
             'feature_extractor_base', 'metric_fid', 'metric_kid')
    return dict(python=sys.version.split()[0], torch=torch.__version__,
                packages={name: importlib.metadata.version(name) for name in
                          ('torch', 'torchvision', 'torch-fidelity', 'numpy', 'Pillow')},
                library_sha256={name: sha(importlib.import_module('torch_fidelity.' + name).__file__) for name in names})


def locked_family(args, protocol):
    if args.split != 'test':
        return None
    require(args.freeze is not None and Path(args.freeze).is_file(), 'Formal test features need the frozen method family')
    frozen = read(args.freeze)
    require(frozen['test_manifest_sha256'] == sha(args.manifest), 'Test manifest differs from frozen family')
    require(isinstance(frozen['methods'], dict), 'Frozen methods must bind exact inference identities')
    require(set(frozen['methods']) == set(protocol['variants']) - {'input', 'gt'}, 'Formal family must include all seven methods')
    return frozen


def evaluation_sources(args, label, protocol, manifest, frozen):
    """Resolve only this feature shard, retaining exact manifest indices and lineage."""
    source_label = args.source_label if label in ('input', 'gt') else label
    kind = label if label in ('input', 'gt') else 'prediction'
    directory = ROOT / 'runs/evaluation' / args.split / source_label
    identity_paths = sorted(directory.glob('shard_*/identity.json'))
    require(identity_paths, f'Missing evaluated source: {source_label}')
    identity = read(identity_paths[0])
    evaluation_shards = identity['shards']
    require(len(identity_paths) == evaluation_shards, 'Incomplete evaluator shard identities')
    require(identity['manifest_sha256'] == sha(args.manifest) and identity['split'] == args.split
            and identity['label'] == source_label and identity['limit'] == 0, 'Evaluated source manifest or scope differs')
    require(identity['image_protocol_sha256'] == sha(args.protocol), 'PNG protocol differs from feature protocol')
    require(identity['evaluator_sha256'] == sha(ROOT / 'code/evaluate_test.py'), 'Source evaluator code changed')
    require(identity['config_sha256'] == sha(identity['config_path']), 'Source model config changed')
    for filename, expected in identity['implementation_sha256'].items():
        require(sha(ROOT / 'code' / filename) == expected, f'Model implementation changed: {filename}')
    for hash_key, path_key in (('checkpoint_sha256', 'checkpoint_path'), ('router_sha256', 'router_path'),
                               ('assignments_sha256', 'assignments_path')):
        if identity[hash_key] is not None:
            require(sha(identity[path_key]) == identity[hash_key], f'Evaluation source changed: {path_key}')
    if identity['bank_sha256']:
        require([sha(path) for path in identity['bank_paths']] == identity['bank_sha256'], 'Expert checkpoints changed')
    if frozen:
        require({key: identity[key] for key in METHOD_KEYS} == frozen['methods'][source_label], 'Source method differs from frozen family')
        require(identity['freeze_sha256'] == sha(args.freeze), 'Source inference used another family freeze')
    common = {key: value for key, value in identity.items() if key != 'shard'}
    # evaluate_test deliberately uses the original evaluator's canonical JSON.
    run_sha = hashlib.sha256(json.dumps(common, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    for index, path in enumerate(identity_paths):
        observed = read(path)
        require(observed['shard'] == index and {key: value for key, value in observed.items() if key != 'shard'} == common,
                'Evaluator shards have different identities')
        status = read(path.parent / 'status.json')
        expected_count = len(manifest[index::evaluation_shards])
        require(status['status'] == 'complete' and status['done'] == status['total'] == expected_count
                and status['all_images_exported'], 'Evaluated source shard is incomplete')
    groups = {row['pair_id']: int(row['group']) for row in read_rows(identity['assignments_path'])} if identity['assignments_path'] else {}
    sources = []
    for position in range(args.shard, len(manifest), args.shards):
        row = manifest[position]
        path = directory / f'shard_{position % evaluation_shards:02d}/records' / (row['pair_id'] + '.json')
        raw = path.read_bytes()
        record = json.loads(raw)
        require(record['dit_calls'] == 1 and record['run_identity_sha256'] == run_sha, 'Invalid evaluator row identity')
        require(all(record[key] == row[key] for key in META), 'Evaluated metadata differs from manifest')
        require(record['group'] == groups.get(row['pair_id']), 'Evaluated condition group differs')
        require(set(record['images']) == {'prediction', 'input', 'gt'}, 'Incomplete row PNG identities')
        item = record['images'][kind]
        expected_path = (ROOT / 'visuals' / args.split / (label if kind != 'prediction' else source_label) /
                         (row['pair_id'] + '.png')).resolve()
        require(item['path'] == str(expected_path), 'Source PNG location differs from export protocol')
        require(len(item['sha256']) == 64, 'Invalid PNG SHA256')
        sources.append(dict({key: row[key] for key in META}, manifest_index=position,
                            condition_label=record.get('condition_label'), group=record['group'],
                            image_path=str(expected_path), image_sha256=item['sha256'],
                            row_path=str(path.resolve()), row_sha256=hashlib.sha256(raw).hexdigest(),
                            run_identity_sha256=run_sha,
                            input_sha256=record['images']['input']['sha256'], gt_sha256=record['images']['gt']['sha256']))
    require(sources, 'Empty distribution feature shard')
    return sources, common


def verify_sources(sources):
    for item in sources:
        require(sha(item['image_path']) == item['image_sha256'], f'Saved PNG changed: {item["pair_id"]}')
        require(sha(item['row_path']) == item['row_sha256'], f'Source evaluation row changed: {item["pair_id"]}')


def load_pixels(item):
    raw = Path(item['image_path']).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == item['image_sha256'], 'PNG changed before decoding')
    with Image.open(io.BytesIO(raw)) as image:
        require(image.format == 'PNG' and image.mode == 'RGB' and image.size == (1024, 576), 'Expected RGB uint8 1024x576 PNG')
        result = np.array(image, dtype=np.uint8, copy=True)
    return result.transpose(2, 0, 1).copy()


def extract_features(sources, protocol, device='cuda'):
    import torch
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')
    device = torch.device(device)
    require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA metric extractor is unavailable')
    extractor = FeatureExtractorInceptionV3(protocol['feature_extractor'], ['2048'],
        feature_extractor_weights_path=protocol['weights_path'], feature_extractor_internal_dtype='float32')
    extractor.to(device).eval().requires_grad_(False)
    require({p.dtype for p in extractor.parameters()} == {torch.float32}, 'Inception is not FP32')
    output = np.empty((len(sources), 2048), dtype=np.float32)
    events = []
    start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for first in range(0, len(sources), protocol['batch_size']):
            batch = torch.from_numpy(np.stack([load_pixels(row) for row in sources[first:first + protocol['batch_size']]])).to(device)
            result = extractor(batch)[0]
            require(batch.dtype == torch.uint8 and result.dtype == torch.float32
                    and result.shape == (len(batch), 2048) and torch.isfinite(result).all().item(), 'Invalid actual Inception feature tensor')
            output[first:first + len(batch)] = result.cpu().numpy()
            events.append(dict(first=first, samples=len(batch), input_dtype=str(batch.dtype),
                               output_dtype=str(result.dtype), autocast=False, finite=True))
            if len(events) % 10 == 0 or first + len(batch) == len(sources):
                print(json.dumps(dict(stage='inception', done=first + len(batch), total=len(sources))), flush=True)
    runtime = dict(device=str(device), seconds=time.monotonic() - start, batches=events,
                   tf32=False, autocast=False, inference=True, parameter_dtype='float32')
    if device.type == 'cuda':
        runtime.update(gpu_uuid=str(torch.cuda.get_device_properties(device).uuid),
                       peak_gpu_bytes=torch.cuda.max_memory_allocated(device))
    return output, runtime


def cache_directory(split, label, shard):
    return ROOT / 'runs/distribution' / split / label / f'shard_{shard:02d}'


def make_identity(args, label, protocol, sources, evaluation, environment):
    return dict(schema=1, split=args.split, label=label, shard=args.shard, shards=args.shards,
                manifest_path=str(Path(args.manifest).resolve()), manifest_sha256=sha(args.manifest),
                protocol_path=str(Path(args.protocol).resolve()), protocol_sha256=sha(args.protocol),
                freeze_sha256=sha(args.freeze) if args.freeze else None,
                extractor_sha256=sha(__file__), weights_sha256=protocol['weights_sha256'],
                environment=environment, evaluation_identity=evaluation,
                source_lineage_sha256=digest(sources), feature_shape=[len(sources), 2048],
                feature_dtype='float32', input_dtype='uint8', batch_size=protocol['batch_size'],
                device_kind=args.device, source_label=args.source_label if label in ('input', 'gt') else label)


def read_cache(directory, identity, sources):
    receipt_path = directory / 'receipt.json'
    require(receipt_path.is_file() and (directory / 'features.npz').is_file(), 'Feature shard has no complete cache pair')
    receipt = read(receipt_path)
    require(receipt['status'] == 'complete' and receipt['identity'] == identity
            and receipt['identity_sha256'] == digest(identity), 'Feature cache identity differs')
    require(read(directory / 'identity.json') == identity and receipt['sources'] == sources, 'Feature metadata lineage differs')
    require(receipt['npz_sha256'] == sha(directory / 'features.npz'), 'Feature cache SHA differs')
    with np.load(directory / 'features.npz', allow_pickle=False) as archive:
        require(set(archive.files) == {'ids', 'features'}, 'Unexpected feature cache keys')
        require(archive['ids'].tolist() == [row['pair_id'] for row in sources], 'Feature ID order differs')
        values = archive['features']
        require(values.dtype == np.float32 and values.shape == (len(sources), 2048)
                and np.isfinite(values).all(), 'Invalid feature cache values')
        values = values.copy()
    verify_sources(sources)
    return values, receipt


def extract(args):
    protocol = load_protocol(args.protocol)
    manifest = read_rows(args.manifest)
    frozen = locked_family(args, protocol)
    require(0 <= args.shard < args.shards, 'Invalid feature shard')
    if args.split == 'test':
        require(args.shards == protocol['shards'] and args.label in protocol['variants'], 'Formal extraction must use the frozen four-shard variants')
    environment = runtime_identity()
    sources, evaluation = evaluation_sources(args, args.label, protocol, manifest, frozen)
    identity = make_identity(args, args.label, protocol, sources, evaluation, environment)
    directory = cache_directory(args.split, args.label, args.shard)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / 'receipt.json').exists() or (directory / 'features.npz').exists():
            read_cache(directory, identity, sources)
            print(json.dumps(dict(status='cache_verified', samples=len(sources), directory=str(directory))), flush=True)
            return
        values, runtime = extract_features(sources, protocol, args.device)
        verify_sources(sources)
        descriptor, name = tempfile.mkstemp(prefix='.features.', suffix='.npz', dir=directory)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                np.savez(stream, ids=np.asarray([row['pair_id'] for row in sources]), features=values)
                stream.flush()
                os.fsync(stream.fileno())
            npz_sha = sha(name)
            Path(name).replace(directory / 'features.npz')
        finally:
            Path(name).unlink(missing_ok=True)
        atomic_json(directory / 'identity.json', identity)
        receipt = dict(status='complete', identity=identity, identity_sha256=digest(identity),
                       npz_sha256=npz_sha, sources=sources, samples=len(sources),
                       finite=True, dtype='float32', runtime=runtime, utc_epoch=time.time())
        atomic_json(directory / 'receipt.json', receipt)
        print(json.dumps(dict(status='complete', label=args.label, shard=args.shard,
                              samples=len(sources), directory=str(directory))), flush=True)


def statistics(features):
    values = np.asarray(features, dtype=np.float64)
    require(values.ndim == 2 and len(values) >= 2 and np.isfinite(values).all(), 'Invalid statistics input')
    return dict(mu=values.mean(axis=0, dtype=np.float64), sigma=np.cov(values, rowvar=False, ddof=1))


def fid_from_statistics(left, right, tolerance=.001):
    from torch_fidelity.metric_fid import fid_statistics_to_metric
    raw = fid_statistics_to_metric(left, right, verbose=False)['frechet_inception_distance']
    require(math.isfinite(raw) and raw >= -tolerance, f'Invalid raw FID: {raw}')
    return dict(fid=max(raw, 0.0), raw_fid=raw, numerical_negative_clamped=raw < 0,
                statistics_dtype='float64', covariance_ddof=1, covariance_regularization=0)


def polynomial_kernel(left, right):
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    return (left @ right.T / left.shape[1] + 1.0) ** 3


def kid_cached(left, right, protocol, reference_kernel=None):
    """Reuse full Gram matrices; keep official mmd2, random draws, mean and std."""
    from torch_fidelity.metric_kid import mmd2
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    require(left.ndim == right.ndim == 2 and left.shape[1] == right.shape[1]
            and len(left) >= 2 and len(right) >= 2, 'Invalid KID features')
    kxx = polynomial_kernel(left, left)
    kyy = polynomial_kernel(right, right) if reference_kernel is None else reference_kernel
    kxy = polynomial_kernel(left, right)
    require(np.isfinite(kxx).all() and np.isfinite(kyy).all() and np.isfinite(kxy).all(), 'Nonfinite kernel')
    count = min(protocol['kid']['subset_size'], len(left), len(right))
    rng = np.random.RandomState(protocol['kid']['seed'])
    values = []
    for _ in range(protocol['kid']['subsets']):
        x = rng.choice(len(left), count, replace=False)
        y = rng.choice(len(right), count, replace=False)
        values.append(float(mmd2(kxx[np.ix_(x, x)], kxy[np.ix_(x, y)], kyy[np.ix_(y, y)])))
    require(np.isfinite(values).all(), 'Nonfinite KID estimate')
    return dict(kid_mean=float(np.mean(values)), kid_subset_std=float(np.std(values, ddof=0)),
                subsets=protocol['kid']['subsets'], subset_size=count, seed=protocol['kid']['seed'],
                values=values, std_is_log_confidence_interval=False, negative_estimates_retained=True,
                implementation='cached polynomial Gram + official torch_fidelity.metric_kid.mmd2; identical draws')


def kid_official(left, right, protocol):
    import torch
    from torch_fidelity.metric_kid import kid_features_to_metric
    return kid_features_to_metric(torch.from_numpy(np.asarray(left, dtype=np.float64)),
        torch.from_numpy(np.asarray(right, dtype=np.float64)), kid_subsets=protocol['kid']['subsets'],
        kid_subset_size=min(protocol['kid']['subset_size'], len(left), len(right)), rng_seed=protocol['kid']['seed'],
        kid_kernel='poly', kid_kernel_poly_degree=3, kid_kernel_poly_gamma=None,
        kid_kernel_poly_coef0=1.0, verbose=False)


def verify_kid_parity(left, right, protocol, tolerance=1e-10):
    actual = kid_cached(left, right, protocol)
    official = kid_official(left, right, protocol)
    errors = dict(mean=abs(actual['kid_mean'] - official['kernel_inception_distance_mean']),
                  std=abs(actual['kid_subset_std'] - official['kernel_inception_distance_std']))
    require(max(errors.values()) <= tolerance, f'Cached KID differs from official: {errors}')
    return dict(status='passed', errors=errors, tolerance=tolerance, official=official,
                subsets=100, subset_size=actual['subset_size'], feature_shape=list(left.shape))


def aggregate(args):
    protocol = load_protocol(args.protocol)
    manifest = read_rows(args.manifest)
    frozen = locked_family(args, protocol)
    labels = args.labels
    require(len(labels) == len(set(labels)) and not {'input', 'gt'} & set(labels), 'Model labels must be unique and exclude references')
    if args.split == 'test':
        require(set(labels) == set(protocol['variants']) - {'input', 'gt'}
                and args.shards == protocol['shards'], 'Formal aggregate requires all methods and four shards')
    environment = runtime_identity()
    features, lineage, receipts = {}, {}, {}
    variants = [*labels, 'input', 'gt']
    for label in variants:
        parts, sources_all, receipt_paths = [], [], []
        for shard in range(args.shards):
            args.shard = shard
            sources, evaluation = evaluation_sources(args, label, protocol, manifest, frozen)
            identity = make_identity(args, label, protocol, sources, evaluation, environment)
            directory = cache_directory(args.split, label, shard)
            values, receipt = read_cache(directory, identity, sources)
            parts.extend(zip(sources, values))
            receipt_paths.append(dict(path=str(directory / 'receipt.json'), sha256=sha(directory / 'receipt.json'),
                                      npz_sha256=receipt['npz_sha256']))
        parts.sort(key=lambda pair: pair[0]['manifest_index'])
        sources_all = [pair[0] for pair in parts]
        require([item['pair_id'] for item in sources_all] == [row['pair_id'] for row in manifest]
                and [item['manifest_index'] for item in sources_all] == list(range(len(manifest))), 'Merged feature coverage/order differs')
        features[label] = np.stack([pair[1] for pair in parts])
        lineage[label], receipts[label] = sources_all, receipt_paths
    for label in labels:
        for index, source in enumerate(lineage[label]):
            require(source['input_sha256'] == lineage['input'][index]['image_sha256']
                    and source['gt_sha256'] == lineage['gt'][index]['image_sha256'], 'Methods do not share identical input/GT exports')
    # Actual cached features verify the official algorithm before pooled reporting.
    witness = min(32, len(manifest))
    parity = verify_kid_parity(features[labels[0]][:witness], features['gt'][:witness], protocol)
    stats_gt = statistics(features['gt'])
    kernel_gt = polynomial_kernel(features['gt'], features['gt'])
    scores = {}
    for label in [*labels, 'input']:
        started = time.monotonic()
        fid = fid_from_statistics(statistics(features[label]), stats_gt, protocol['fid']['numerical_negative_tolerance'])
        kid = kid_cached(features[label], features['gt'], protocol, reference_kernel=kernel_gt)
        scores[label] = dict(**fid, **kid, metric_cpu_seconds=time.monotonic() - started)
        print(json.dumps(dict(label=label, fid=fid['fid'], kid_mean=kid['kid_mean'], kid_subset_std=kid['kid_subset_std'])), flush=True)
    result = dict(status='passed', scope='formal' if args.split == 'test' else 'engineering_only',
                  split=args.split, manifest_sha256=sha(args.manifest), protocol_sha256=sha(args.protocol),
                  code_sha256=sha(__file__), freeze_sha256=sha(args.freeze) if args.freeze else None,
                  environment=environment, samples=len(manifest),
                  physical_exposures=len({row['exposure_key'] for row in manifest}),
                  scenes=len({row['scene'] for row in manifest}), logs=len({row['log'] for row in manifest}),
                  pair_variants_retained=True, aggregation='pooled full ordered pair manifest; same GT distribution',
                  reference='gt', feature_receipts=receipts, kid_official_parity=parity, metrics=scores,
                  uncertainty='KID subset SD is not an independent log/scene confidence interval',
                  no_diffusion_inference=True, utc_epoch=time.time())
    destination = Path(args.out)
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination / 'summary.json', result)
    with (destination / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['method', 'fid', 'raw_fid', 'kid_mean', 'kid_subset_std', 'subsets', 'subset_size', 'samples'])
        writer.writeheader()
        writer.writerows(dict(method=label, samples=len(manifest), **{key: scores[label][key] for key in
                          ('fid', 'raw_fid', 'kid_mean', 'kid_subset_std', 'subsets', 'subset_size')}) for label in scores)
    atomic_json(destination / 'audit.json', dict(status='passed', summary_sha256=sha(destination / 'summary.json'),
                metrics_csv_sha256=sha(destination / 'metrics.csv'), complete_ids=True, image_hashes_verified=True,
                metadata_verified=True, finite_features=True, protocol_sha256=sha(args.protocol)))


def self_test(args):
    protocol = load_protocol(args.protocol)
    runtime = runtime_identity()
    a = dict(mu=np.zeros(3), sigma=np.diag([1., 4., 9.]))
    b = dict(mu=np.ones(3), sigma=np.diag([4., 9., 16.]))
    analytic = fid_from_statistics(a, b)
    require(abs(analytic['raw_fid'] - 6.0) < 1e-12, 'Analytic diagonal Gaussian FID differs')
    x = np.asarray([[0., 1.], [2., 5.], [4., 3.]])
    observed = statistics(x)
    require(np.array_equal(observed['mu'], [2., 3.]) and np.array_equal(observed['sigma'], [[4., 2.], [2., 4.]]),
            'Unbiased sample covariance differs from independent hand calculation')
    rng = np.random.default_rng(867)
    left, right = rng.normal(size=(41, 16)), rng.normal(size=(47, 16)) + .1
    parity = verify_kid_parity(left, right, protocol)
    # Independently sum unbiased within and cross kernels on a tiny fixture.
    tiny_x, tiny_y = np.asarray([[0., 0.], [1., 0.], [0., 2.]]), np.asarray([[1., 1.], [2., 0.], [0., 1.]])
    kernel = lambda u, v: (float(np.dot(u, v)) / 2 + 1) ** 3
    within_x = sum(kernel(u, v) for i, u in enumerate(tiny_x) for j, v in enumerate(tiny_x) if i != j) / 6
    within_y = sum(kernel(u, v) for i, u in enumerate(tiny_y) for j, v in enumerate(tiny_y) if i != j) / 6
    cross = sum(kernel(u, v) for u in tiny_x for v in tiny_y) / 9
    expected = within_x + within_y - 2 * cross
    actual = kid_cached(tiny_x, tiny_y, protocol)
    require(abs(actual['kid_mean'] - expected) < 1e-12, 'KID differs from independent finite kernel sum')
    result = dict(status='passed', tests=['analytic_FID', 'unbiased_covariance', 'KID_official_100_subsets', 'KID_independent_kernel_sum'],
                  analytic_fid_expected=6, analytic_fid_actual=analytic['raw_fid'],
                  kid_parity=parity, independent_kid_expected=expected, independent_kid_actual=actual['kid_mean'],
                  code_sha256=sha(__file__), protocol_sha256=sha(args.protocol), environment=runtime,
                  no_gpu_used=True, no_test_pixels=True)
    atomic_json(args.out, result)
    print(json.dumps(dict(status='passed', output=str(args.out), kid_parity_errors=parity['errors'])), flush=True)


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('extract', 'aggregate'):
        sub = actions.add_parser(name)
        sub.add_argument('--manifest', type=Path, required=True)
        sub.add_argument('--split', choices=['test', 'engineering'], required=True)
        sub.add_argument('--protocol', type=Path, default=ROOT / 'configs/distribution.json')
        sub.add_argument('--freeze', type=Path)
        sub.add_argument('--shards', type=int, default=4)
        sub.add_argument('--source-label', default='B0')
        sub.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
        if name == 'extract':
            sub.add_argument('--label', required=True)
            sub.add_argument('--shard', type=int, required=True)
        else:
            sub.add_argument('--labels', nargs='+', required=True)
            sub.add_argument('--out', type=Path, required=True)
    sub = actions.add_parser('self-test')
    sub.add_argument('--protocol', type=Path, default=ROOT / 'configs/distribution.json')
    sub.add_argument('--out', type=Path, default=ROOT / 'audit/distribution_math.json')
    args = parser.parse_args()
    if args.action == 'extract':
        extract(args)
    elif args.action == 'aggregate':
        aggregate(args)
    else:
        self_test(args)


if __name__ == '__main__':
    main()
