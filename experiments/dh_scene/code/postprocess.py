"""Concurrent, resumable FID/KID on frozen PNG exports; never run diffusion.

Metric implementation/runtime are locked on first invocation, after the model,
image export and metric protocol have already been frozen by finalize.py.
This supervisor does not launch FVD, benchmarking or training.
"""
import argparse
import asyncio
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

from jobs import ROOT, acquire_lock, execute, save_json

LABELS = ('B0', 'G_continue', 'E0', 'E1', 'mean', 'routed', 'permuted')
VARIANTS = (*LABELS, 'input', 'gt')
RUNTIME_CODE = (
    'import sys; from distribution import runtime_identity,sha,atomic_json; '
    'atomic_json(sys.argv[1],dict(status="passed",environment=runtime_identity(),'
    'code_sha256=sha(sys.argv[2]),no_test_pixels=True,no_gpu_context=True))'
)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def immutable(path, value):
    if Path(path).exists():
        require(read(path) == value, f'Frozen metric implementation/runtime changed: {path}')
    else:
        save_json(path, value)


def verify_inputs(root, family_path):
    family = read(family_path)
    require(family.get('status') == 'passed' and family.get('method_family_locked') is True,
            'A completed model-family freeze is required')
    require(set(family['methods']) == set(LABELS), 'FID/KID must evaluate exactly the frozen seven model methods')
    protocol_path = Path(family['distribution_protocol_path'])
    require(sha(protocol_path) == family['distribution_protocol_sha256'] == family['image_protocol_sha256'],
            'The predeclared image/metric protocol changed')
    protocol = read(protocol_path)
    require(protocol['variants'] == list(VARIANTS) and protocol['shards'] == 4, 'Metric variants or shard count changed')
    require(sha(protocol['weights_path']) == protocol['weights_sha256'], 'Inception weights changed')
    manifest = root / 'data/test.jsonl'
    require(sha(manifest) == family['test_manifest_sha256'], 'Test manifest changed')
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    require(rows and len({row['pair_id'] for row in rows}) == len(rows), 'Empty/duplicate test IDs')
    audit_path = root / 'reports/analysis/test/final/audit.json'
    audit = read(audit_path)
    require(audit.get('status') == 'passed' and audit['manifest_sha256'] == sha(manifest),
            'Full paired test analysis must pass before distribution metrics')
    require(audit.get('evaluator_sha256') == family['test_evaluator_sha256'], 'Core audit references another evaluator')
    require(set(audit['methods']) == set(LABELS), 'Core analysis omits a model method')
    for label in LABELS:
        item = audit['methods'][label]
        identity = item['identity']
        require(item['status'] == 'passed' and item['pairs'] == len(rows), 'Core method lacks full coverage')
        require(identity['freeze_sha256'] == sha(family_path), 'Core predictions use another method family')
        require({key: identity[key] for key in family['methods'][label]} == family['methods'][label],
                'Core identity does not match the frozen method')
    return family, protocol, manifest, audit_path, len(rows)


def verify_engineering(root, family, protocol):
    ready_path = root / 'audit/distribution_ready.json'
    ready = read(ready_path)
    code_sha = sha(root / 'code/distribution.py')
    require(ready.get('status') == 'passed', 'FID/KID engineering checks have not all passed')
    require(ready['code_sha256'] == code_sha and ready['protocol_sha256'] == family['distribution_protocol_sha256']
            and ready['weights_sha256'] == protocol['weights_sha256'], 'Engineering evidence refers to another implementation/protocol/weight')
    evidence = ready['evidence']
    evidence = list(evidence.values()) if isinstance(evidence, dict) else evidence
    require(evidence, 'Engineering evidence paths/hashes are missing')
    for item in evidence:
        require(sha(item['path']) == item['sha256'], 'Engineering evidence was changed after verification')
    math_path = root / 'audit/distribution_engineering/math.json'
    inception_path = root / 'audit/distribution_engineering/inception.json'
    required = {str(math_path): sha(math_path), str(inception_path): sha(inception_path)}
    bound = {item['path']: item['sha256'] for item in evidence}
    require(all(bound.get(path) == digest for path, digest in required.items()), 'Ready receipt does not bind actual math and image-engineering checks')
    math_receipt, image_receipt = read(math_path), read(inception_path)
    require(math_receipt['status'] == 'passed' and math_receipt['code_sha256'] == code_sha
            and math_receipt['protocol_sha256'] == family['distribution_protocol_sha256'], 'Math checks are stale or incomplete')
    require(math_receipt['no_test_pixels'] is True and math_receipt['no_gpu_used'] is True,
            'Analytic metric checks have the wrong scope')
    require(math_receipt['analytic_fid_expected'] == math_receipt['analytic_fid_actual'] == 6,
            'Analytic Gaussian FID check did not pass')
    require(abs(math_receipt['independent_kid_expected'] - math_receipt['independent_kid_actual']) < 1e-12,
            'Independent unbiased KID calculation differs')
    require(image_receipt['status'] == 'passed' and image_receipt['validation_only'] is True
            and image_receipt['test_pixels_accessed'] is False and image_receipt['samples'] >= 8
            and image_receipt['feature_shape'] == [image_receipt['samples'], 2048]
            and image_receipt['official_extractor_max_absolute_error'] == 0
            and image_receipt['aggregate_status'] == 'passed'
            and image_receipt['distribution_sha256'] == code_sha
            and image_receipt['protocol_sha256'] == family['distribution_protocol_sha256'],
            'Actual Inception/PNG engineering equivalence is missing')
    for parity in (math_receipt['kid_parity'], image_receipt['actual_feature_kid_official_parity']):
        require(parity['status'] == 'passed' and parity['subsets'] == 100
                and max(parity['errors'].values()) <= parity['tolerance'] <= 1e-10,
                'Actual official KID parity did not pass')
    require(ready['environment'] == math_receipt['environment'] == image_receipt['environment'],
            'Engineering checks used different library runtimes')
    return ready_path, ready


def freeze_metric_implementation(root, family_path, family, protocol, audit_path, ready_path, ready, probe_path):
    probe = read(probe_path)
    require(probe['status'] == 'passed' and probe['no_test_pixels'] is True and probe['no_gpu_context'] is True,
            'Metric runtime preflight failed')
    require(probe['environment'] == ready['environment'] and probe['code_sha256'] == ready['code_sha256'],
            'The current metric runtime differs from the verified runtime')
    source_paths = [root / 'code/postprocess.py', root / 'code/distribution.py', root / 'code/jobs.py',
                    root / 'run.sh', ready_path, probe_path, audit_path,
                    Path(family['distribution_protocol_path']), Path(protocol['weights_path'])]
    lock = dict(status='passed', scope='FID/KID implementation/runtime frozen before first formal feature extraction',
        family_path=str(family_path), family_sha256=sha(family_path), test_manifest_sha256=family['test_manifest_sha256'],
        protocol_sha256=family['distribution_protocol_sha256'], weights_sha256=protocol['weights_sha256'],
        code_sha256=ready['code_sha256'], environment=ready['environment'], variants=list(VARIANTS), shards=4,
        source_sha256={str(path): sha(path) for path in source_paths},
        no_model_selection=True, no_diffusion_inference=True)
    path = family_path.parent / 'distribution_lock.json'
    immutable(path, lock)
    return path, lock


def verify_cache_receipt(root, label, shard, lock, expected_count):
    directory = root / 'runs/distribution/test' / label / f'shard_{shard:02d}'
    receipt = read(directory / 'receipt.json')
    identity = receipt['identity']
    expected = dict(label=label, shard=shard, shards=4, split='test',
        manifest_sha256=lock['test_manifest_sha256'], freeze_sha256=lock['family_sha256'],
        protocol_sha256=lock['protocol_sha256'], weights_sha256=lock['weights_sha256'],
        extractor_sha256=lock['code_sha256'], environment=lock['environment'],
        feature_shape=[expected_count, 2048], feature_dtype='float32', input_dtype='uint8', device_kind='cuda')
    require(receipt['status'] == 'complete' and receipt['samples'] == expected_count
            and receipt['finite'] is True and receipt['dtype'] == 'float32', 'Incomplete Inception cache receipt')
    require(all(identity.get(key) == value for key, value in expected.items()), 'Inception cache uses another frozen metric identity')
    require(read(directory / 'identity.json') == identity and receipt['npz_sha256'] == sha(directory / 'features.npz'),
            'Inception cache file/metadata checksum differs')
    require(len(receipt['sources']) == expected_count
            and len({item['pair_id'] for item in receipt['sources']}) == expected_count,
            'Inception cache source IDs are incomplete/duplicated')
    return dict(path=str(directory / 'receipt.json'), sha256=sha(directory / 'receipt.json'),
                npz_sha256=receipt['npz_sha256'])


async def extract_all(root, family_path, protocol_path, manifest, gpus, lock, count):
    queue = asyncio.Queue()
    for label in VARIANTS:
        for shard in range(4):
            queue.put_nowait((label, shard))
    receipts = {}
    async def worker(device):
        while True:
            try:
                label, shard = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            # The extractor validates and reuses a complete cache without a new
            # Inception forward. Corrupt/partial caches are explicit errors.
            await execute(f'fid_{label}_{shard:02d}', ['code/distribution.py', 'extract',
                '--manifest', str(manifest), '--split', 'test', '--label', label,
                '--shard', str(shard), '--shards', '4', '--protocol', str(protocol_path),
                '--freeze', str(family_path), '--device', 'cuda'], [device])
            expected_count = len(range(shard, count, 4))
            receipts[f'{label}/{shard}'] = verify_cache_receipt(root, label, shard, lock, expected_count)
            queue.task_done()
    async with asyncio.TaskGroup() as group:
        for device in gpus:
            group.create_task(worker(device))
    return receipts


def verify_summary(root, lock, count):
    directory = root / 'reports/distribution/test'
    summary, audit = read(directory / 'summary.json'), read(directory / 'audit.json')
    expected = dict(status='passed', scope='formal', split='test', samples=count,
        manifest_sha256=lock['test_manifest_sha256'], freeze_sha256=lock['family_sha256'],
        protocol_sha256=lock['protocol_sha256'], code_sha256=lock['code_sha256'],
        environment=lock['environment'], reference='gt', no_diffusion_inference=True)
    require(all(summary.get(key) == value for key, value in expected.items()), 'FID/KID summary does not match the frozen metric identity')
    require(audit['status'] == 'passed' and audit['summary_sha256'] == sha(directory / 'summary.json')
            and audit['metrics_csv_sha256'] == sha(directory / 'metrics.csv')
            and all(audit[key] is True for key in ('complete_ids', 'image_hashes_verified', 'metadata_verified', 'finite_features')),
            'FID/KID aggregation audit is incomplete or its outputs changed')
    require(set(summary['metrics']) == set((*LABELS, 'input')), 'FID/KID result omits a method or the input reference')
    for metric in summary['metrics'].values():
        require(all(isinstance(metric[key], (int, float)) and math.isfinite(metric[key]) for key in
                    ('fid', 'raw_fid', 'kid_mean', 'kid_subset_std')), 'Nonfinite FID/KID results')
        require(metric['fid'] >= 0 and metric['kid_subset_std'] >= 0 and metric['subsets'] == 100,
                'Invalid distribution metric statistic')
    return dict(summary_sha256=sha(directory / 'summary.json'), audit_sha256=sha(directory / 'audit.json'))


async def main_async(args):
    root, family_path = ROOT, args.family.resolve()
    require(family_path.is_relative_to(root), 'Metric artifacts must remain within dh_scene')
    with ExitStack() as stack:
        acquire_lock(root / 'runs/distribution_supervisor.lock', stack)
        family, protocol, manifest, audit_path, count = verify_inputs(root, family_path)
        ready_path, ready = verify_engineering(root, family, protocol)
        protocol_path = Path(family['distribution_protocol_path'])
        output = family_path.parent
        status_path = output / 'distribution_status.json'
        save_json(status_path, dict(status='runtime_preflight', family_sha256=sha(family_path)))
        try:
            probe_path = output / 'distribution_runtime.json'
            await execute('fid_runtime', ['-c', RUNTIME_CODE, str(probe_path), str(root / 'code/distribution.py')], [])
            lock_path, lock = freeze_metric_implementation(root, family_path, family, protocol, audit_path,
                                                         ready_path, ready, probe_path)
            save_json(status_path, dict(status='extracting', lock_sha256=sha(lock_path), jobs=36, gpus=args.gpus))
            receipts = await extract_all(root, family_path, protocol_path, manifest, args.gpus, lock, count)
            save_json(status_path, dict(status='aggregating', lock_sha256=sha(lock_path), completed_feature_shards=len(receipts)))
            # Aggregate uses CPU float64 statistics but retains the extraction
            # device_kind='cuda' in its cache identity. It allocates no CUDA model.
            await execute('fid_aggregate', ['code/distribution.py', 'aggregate', '--manifest', str(manifest),
                '--split', 'test', '--labels', *LABELS, '--shards', '4', '--protocol', str(protocol_path),
                '--freeze', str(family_path), '--out', str(root / 'reports/distribution/test'), '--device', 'cuda'], [])
            result = verify_summary(root, lock, count)
            save_json(status_path, dict(status='complete', lock_sha256=sha(lock_path), samples=count,
                completed_feature_shards=len(receipts), feature_receipts=receipts, **result))
            print(json.dumps(dict(status='complete', samples=count, methods=len(LABELS), metrics=['FID', 'KID'])))
        except BaseException as error:
            save_json(status_path, dict(status='failed', error=str(error), resumable=True))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', type=Path, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', default=list(range(8)))
    args = parser.parse_args()
    require(sorted(args.gpus) == list(range(8)), 'Use the eight authorized distinct GPUs for metric extraction')
    asyncio.run(main_async(args))


if __name__ == '__main__':
    main()
