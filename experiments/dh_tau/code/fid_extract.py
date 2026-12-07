"""Frozen-protocol FID Inception features, without diffusion inference.

Formal caches preserve the exact manifest line order and every pair's weight.
Smoke output (--limit) is isolated and cannot be mistaken for a formal cache.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
GRID = [50, 100, 175, 250, 350, 500, 750]
VARIANTS = ['gt', 'input'] + [f'tau_{tau}' for tau in GRID]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def runtime_environment():
    import torch
    import numpy
    import PIL
    import torch_fidelity
    import torch_fidelity.feature_extractor_inceptionv3 as inception
    import torch_fidelity.interpolate_compat_tensorflow as interpolation
    import torch_fidelity.feature_extractor_base as base
    return {'python': sys.version.split()[0], 'torch_runtime': torch.__version__,
            'packages': {name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'torch-fidelity', 'numpy', 'Pillow')},
            'library_sources': {Path(module.__file__).name: sha(module.__file__) for module in (inception, interpolation, base)},
            'numpy_runtime': numpy.__version__, 'pillow_runtime': PIL.__version__, 'torch_fidelity_runtime': torch_fidelity.__version__}


def source_plan(split, variant, limit, protocol):
    manifest_path = ROOT / f'audit/{split}.jsonl'
    require(sha(manifest_path) == protocol['manifests'][split], 'Frozen manifest checksum differs')
    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    require(len(manifest) == protocol['sample_counts'][split], 'Frozen manifest count differs')
    require(len({r['exposure_id'] for r in manifest}) == len(manifest), 'Duplicate pair IDs')
    if limit is not None:
        require(0 < limit <= len(manifest), 'Smoke limit must be positive and no larger than manifest')
        manifest = manifest[:limit]
    output = variant.startswith('tau_')
    directory = None
    expected_row_identity = None
    if output:
        tau = int(variant[4:])
        directory = ROOT / 'runs/single' / split / variant
        identity = read(directory / 'identity.json')
        expected = {'protocol_sha256': sha(ROOT / 'audit/protocol.json'), 'manifest_sha256': sha(manifest_path),
                    'core_sha256': sha(ROOT / 'code/core.py'), 'scan_sha256': sha(ROOT / 'code/scan.py'),
                    'tau': tau, 'protocol': 'single_history0'}
        require(identity == expected, 'Original prediction directory identity differs')
        expected_row_identity = hashlib.sha256(json.dumps(expected, sort_keys=True, allow_nan=False).encode()).hexdigest()
    sources = []
    for position, record in enumerate(manifest):
        item = {'id': record['exposure_id'], 'scene': record['scene'], 'camera': record['camera'],
                'sample_data_token': record['sample_data_token'], 'timestamp_us': record['timestamp_us'],
                'manifest_index': position}
        if output:
            row_path = directory / 'rows' / f'{record["exposure_id"]}.json'
            raw = row_path.read_bytes()
            row = json.loads(raw)
            require(row['id'] == item['id'] and row['scene'] == item['scene'] and row['camera'] == item['camera']
                    and row['tau'] == tau and row['protocol'] == 'single_history0' and row['dit_calls'] == 1
                    and row['identity_sha256'] == expected_row_identity, 'Original prediction row identity differs')
            item.update(image_path=str(directory / 'images' / f'{item["id"]}.png'), image_sha256=row['image_sha256'],
                        row_path=str(row_path), row_sha256=hashlib.sha256(raw).hexdigest())
        else:
            item.update(image_path=record['paths'][variant], image_sha256=record['files'][variant]['sha256'])
        sources.append(item)
    return sources


def validate_sources(sources):
    for item in sources:
        require(sha(item['image_path']) == item['image_sha256'], f'Source PNG checksum differs: {item["id"]}')
        if item.get('row_path'):
            require(sha(item['row_path']) == item['row_sha256'], f'Source output row checksum differs: {item["id"]}')


def output_paths(split, variant, limit):
    directory = ROOT / 'runs/fid' / ('features' if limit is None else 'smoke') / split
    name = variant if limit is None else f'{variant}_n{limit}'
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f'{name}.npz', directory / f'{name}.json'


def validate_cache(npz_path, meta_path, identity, sources):
    import numpy as np
    require(npz_path.exists() == meta_path.exists(), f'Incomplete atomic cache pair; preserve and investigate: {npz_path}')
    if not meta_path.exists():
        return None
    metadata = read(meta_path)
    require(metadata.get('status') == 'complete' and metadata.get('scope') == identity['scope'], 'Unfinished/wrong-scope cache')
    require(metadata.get('identity') == identity and metadata.get('identity_sha256') == digest(identity), 'Existing feature identity differs; refuse reuse/overwrite')
    require(metadata.get('sources') == sources, 'Existing feature source lineage differs')
    require(metadata['npz_sha256'] == sha(npz_path), 'Feature NPZ checksum differs')
    with np.load(npz_path, allow_pickle=False) as archive:
        require(set(archive.files) == {'ids', 'scenes', 'features'}, 'Unexpected feature archive fields')
        require(archive['ids'].tolist() == [r['id'] for r in sources], 'Cached pair order differs')
        require(archive['scenes'].tolist() == [r['scene'] for r in sources], 'Cached scene order differs')
        features = archive['features']
        require(features.dtype == np.float32 and features.shape == (len(sources), 2048) and np.isfinite(features).all(), 'Invalid cached feature tensor')
    require(metadata['feature_shape'] == [len(sources), 2048] and metadata['feature_dtype'] == 'float32' and metadata['finite'] is True, 'Invalid cached actual tensor metadata')
    validate_sources(sources)
    return metadata


def load_pixels(item, variant):
    import numpy as np
    from PIL import Image
    content = Path(item['image_path']).read_bytes()
    require(hashlib.sha256(content).hexdigest() == item['image_sha256'], f'Image changed before extraction: {item["id"]}')
    with Image.open(io.BytesIO(content)) as image:
        if variant.startswith('tau_'):
            require(image.format == 'PNG' and image.mode == 'RGB' and image.size == (1024, 576), 'Prediction must be original RGB1024x576 PNG')
        else:
            image = image.convert('RGB').resize((1024, 576), Image.Resampling.LANCZOS)
        array = np.array(image, dtype=np.uint8, copy=True)
    return array.transpose(2, 0, 1).copy()


def extract(args, protocol, environment, sources):
    import numpy as np
    import torch
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    device = torch.device(args.device)
    require(device.type != 'cuda' or torch.cuda.is_available(), 'Requested GPU is unavailable')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')
    model = FeatureExtractorInceptionV3(protocol['feature_extractor'], ['2048'],
                feature_extractor_weights_path=protocol['weights_path'], feature_extractor_internal_dtype='float32').to(device).eval()
    model.requires_grad_(False)
    require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()), 'Metric backbone is not frozen/eval')
    require({p.dtype for p in model.parameters()} == {torch.float32}, 'Metric backbone is not FP32')
    features = np.empty((len(sources), 2048), dtype=np.float32)
    events = []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for first in range(0, len(sources), args.batch_size):
            selected = sources[first:first + args.batch_size]
            arrays = list(pool.map(lambda row: load_pixels(row, args.variant), selected))
            batch = torch.from_numpy(np.stack(arrays)).to(device)
            require(batch.dtype == torch.uint8 and batch.shape[1:] == (3, 576, 1024), 'Actual feature input differs')
            require(not torch.is_autocast_enabled(device.type), 'Autocast unexpectedly enabled')
            result = model(batch)[0]
            require(result.dtype == torch.float32 and list(result.shape) == [len(selected), 2048] and torch.isfinite(result).all().item(), 'Invalid actual Inception features')
            features[first:first + len(selected)] = result.cpu().numpy()
            events.append({'first_manifest_index': first, 'samples': len(selected), 'input_dtype': str(batch.dtype),
                           'input_shape': list(batch.shape), 'output_dtype': str(result.dtype), 'output_shape': list(result.shape),
                           'finite': True, 'autocast_enabled': False})
            if len(events) % 10 == 0 or first + len(selected) == len(sources):
                print(json.dumps({'stage': 'extract', 'split': args.split, 'variant': args.variant,
                                  'completed': first + len(selected), 'total': len(sources)}), flush=True)
    require(np.isfinite(features).all(), 'Non-finite final features')
    runtime = {'device': args.device, 'seconds': time.monotonic() - started, 'model_training': model.training,
               'model_parameters_dtype': 'torch.float32', 'requires_grad': False,
               'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32,
               'autocast': False, 'cudnn_benchmark': torch.backends.cudnn.benchmark,
               'cudnn_deterministic': torch.backends.cudnn.deterministic,
               'batches': events, 'feature_min': float(features.min()), 'feature_max': float(features.max()),
               'feature_mean': float(features.mean(dtype=np.float64)), 'environment': environment}
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        runtime.update(gpu_name=properties.name, gpu_uuid=str(properties.uuid), peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    return features, runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['val', 'test'])
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--check-env', action='store_true')
    args = parser.parse_args()
    environment = runtime_environment()
    if args.check_env:
        print(json.dumps({'status': 'imports_passed', 'cuda_requested': False, **environment}, indent=2), flush=True)
        return
    require(args.split is not None and args.variant is not None, '--split and --variant are required')
    require(args.batch_size > 0 and 1 <= args.workers <= 8, 'Invalid batch size / CPU workers')
    protocol_path = ROOT / 'audit/fid/protocol.json'
    protocol = read(protocol_path)
    require(protocol['schema_version'] == 1 and protocol['grid'] == GRID and protocol['feature_dim'] == 2048, 'Unexpected frozen FID protocol')
    require(protocol['feature_extractor'] == 'inception-v3-compat' and protocol['internal_dtype'] == 'float32', 'Unexpected feature extractor')
    require(protocol['precision']['tf32'] is False and protocol['precision']['autocast'] is False, 'Unexpected precision protocol')
    require(protocol['main_protocol_sha256'] == sha(ROOT / 'audit/protocol.json'), 'Original protocol changed')
    require(environment['torch_fidelity_runtime'] == protocol['feature_library_version'] == '0.4.0', 'FID library version changed')
    require(environment['pillow_runtime'] == '11.1.0', 'Use frozen-container Pillow11.1.0')
    require(sha(protocol['weights_path']) == protocol['weights_sha256'], 'Inception weight checksum differs')
    selection_sha = None
    if args.split == 'test' and args.limit is None:
        selection_path = ROOT / 'audit/fid/selection.json'
        require(selection_path.is_file(), 'Formal test features require a locked validation FID choice')
        selection = read(selection_path)
        require(selection.get('status') == 'locked' and selection.get('selected_tau') in GRID, 'Invalid validation FID lock')
        if 'protocol_sha256' in selection:
            require(selection['protocol_sha256'] == sha(protocol_path), 'Validation FID lock uses another protocol')
        selection_sha = sha(selection_path)
    sources = source_plan(args.split, args.variant, args.limit, protocol)
    identity = {'schema_version': 1, 'scope': 'formal' if args.limit is None else 'smoke',
                'split': args.split, 'variant': args.variant, 'limit': args.limit,
                'protocol_sha256': sha(protocol_path), 'main_protocol_sha256': protocol['main_protocol_sha256'],
                'manifest_sha256': sha(ROOT / f'audit/{args.split}.jsonl'),
                'extractor_code_sha256': sha(__file__), 'runner_sha256': sha(ROOT / 'fid_run.sh'),
                'weights_sha256': protocol['weights_sha256'], 'feature_extractor': protocol['feature_extractor'],
                'feature_library_version': environment['torch_fidelity_runtime'], 'library_sources': environment['library_sources'],
                'runtime_packages': environment['packages'], 'source_lineage_sha256': digest(sources),
                'feature_dim': 2048, 'input_dtype': 'uint8', 'feature_dtype': 'float32',
                'batch_size': args.batch_size, 'device_kind': args.device, 'tf32': False, 'autocast': False,
                'fid_selection_sha256': selection_sha, 'ordering': 'frozen manifest line order, duplicates retain pair weights'}
    npz_path, meta_path = output_paths(args.split, args.variant, args.limit)
    lock_path = meta_path.with_suffix('.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = validate_cache(npz_path, meta_path, identity, sources)
        if existing is not None:
            print(json.dumps({'status': 'cache_verified', 'split': args.split, 'variant': args.variant, 'samples': len(sources),
                              'npz': str(npz_path), 'identity_sha256': digest(identity)}), flush=True)
            return
        features, runtime = extract(args, protocol, environment, sources)
        validate_sources(sources)
        # No completion sidecar is visible until both feature bytes and metadata
        # are finished. An orphan NPZ without its sidecar is explicitly rejected.
        import numpy as np
        temp = npz_path.with_name(f'.{npz_path.stem}.{uuid.uuid4().hex}.tmp.npz')
        with temp.open('wb') as stream:
            np.savez(stream, ids=np.asarray([r['id'] for r in sources]), scenes=np.asarray([r['scene'] for r in sources]), features=features)
            stream.flush()
            os.fsync(stream.fileno())
        npz_hash = sha(temp)
        metadata = {'schema_version': 1, 'status': 'complete', 'scope': identity['scope'], 'identity': identity,
                    'identity_sha256': digest(identity), 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                    'split': args.split, 'variant': args.variant, 'samples': len(sources),
                    'feature_shape': list(features.shape), 'feature_dtype': str(features.dtype), 'finite': bool(np.isfinite(features).all()),
                    'npz_sha256': npz_hash, 'sources': sources, 'runtime': runtime,
                    'scene_counts': dict(Counter(r['scene'] for r in sources)),
                    'unique_physical_exposures': len({r['sample_data_token'] for r in sources}),
                    'unique_source_image_hashes': len({r['image_sha256'] for r in sources}),
                    'protocol_default_batch_size': protocol['batch_size'], 'batch_size_matches_protocol': args.batch_size == protocol['batch_size']}
        temp.replace(npz_path)
        atomic_json(meta_path, metadata)
        print(json.dumps({'status': 'complete', 'split': args.split, 'variant': args.variant, 'scope': identity['scope'],
                          'samples': len(sources), 'npz': str(npz_path), 'npz_sha256': npz_hash,
                          'identity_sha256': digest(identity), 'feature_shape': list(features.shape), 'feature_dtype': str(features.dtype)}), flush=True)


if __name__ == '__main__':
    main()
