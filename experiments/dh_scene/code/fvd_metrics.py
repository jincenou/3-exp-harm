"""Author-I3D FVD on frozen real clips; no image generation or test selection."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path('/mnt/ojc/workplace2/dh_scene')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def frechet(features, reference):
    """Exact sample-covariance Frechet distance, stable when N is less than D."""
    x, y = np.asarray(features, np.float64), np.asarray(reference, np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(len(x), len(y)) < 2:
        raise ValueError('FVD requires at least two real and generated vectors of equal dimension')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite FVD features')
    mx, my = x.mean(0), y.mean(0)
    a, b = (x - mx) / np.sqrt(len(x) - 1), (y - my) / np.sqrt(len(y) - 1)
    mean_term = float(np.sum((mx - my) ** 2))
    trace_term = float(np.sum(a * a) + np.sum(b * b))
    cross_trace = float(np.linalg.svd(a @ b.T, compute_uv=False).sum())
    value = mean_term + trace_term - 2 * cross_trace
    if value < -1e-10 * max(1, mean_term + trace_term):
        raise ValueError('Numerically invalid negative Frechet distance')
    return max(0.0, value)


def load_protocol():
    path = ROOT / 'configs/fvd.json'
    cfg = json.loads(path.read_text())
    metadata = json.loads((ROOT / 'audit/fvd_metadata.json').read_text())
    if not cfg['locked_before_test_pixels'] or metadata['status'] != 'passed':
        raise ValueError('FVD metadata protocol is not locked')
    weight, manifest = ROOT / cfg['weights'], ROOT / cfg['clip_manifest']
    if sha(weight) != cfg['weights_sha256'] or sha(manifest) != cfg['clip_manifest_sha256']:
        raise ValueError('FVD detector or frozen clip identity changed')
    if metadata['clip_manifest_sha256'] != sha(manifest):
        raise ValueError('FVD metadata receipt and clips disagree')
    clips = [json.loads(line) for line in manifest.read_text().splitlines()]
    if len(clips) != cfg['expected_clips'] or any(len(row['pair_ids']) != cfg['frames'] for row in clips):
        raise ValueError('FVD clip count or frame count differs')
    return cfg, clips, metadata


def detector(cfg, device):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = torch.jit.load(str(ROOT / cfg['weights']), map_location=device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def verify():
    """CPU-only model/resize witness with synthetic pixels; no dataset pixels."""
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(4)
    cfg, clips, metadata = load_protocol()
    model = detector(cfg, 'cpu')
    random = np.random.default_rng(1729)
    x = torch.from_numpy(random.integers(0, 256, size=(1, 3, 16, 32, 48), dtype=np.uint8)).float()
    started = time.monotonic()
    with torch.inference_mode():
        actual = model(x, **cfg['detector_kwargs'])
        repeat = model(x, **cfg['detector_kwargs'])
        preprocessed = F.interpolate((2 * x / 255 - 1).view(1, 48, 32, 48),
                                     size=(224, 224), mode='bilinear', align_corners=False).view(1, 3, 16, 224, 224)
        manual = model(preprocessed, rescale=False, resize=False, return_features=True)
    repeat_error = float((actual - repeat).abs().max())
    resize_error = float((actual - manual).abs().max())
    if actual.shape != (1, 400) or not torch.isfinite(actual).all() or repeat_error > 1e-6 or resize_error > 1e-5:
        raise ValueError('Author I3D synthetic output/preprocessing witness failed')
    if torch.all(actual >= 0) and abs(float(actual.sum()) - 1) < 1e-5:
        raise ValueError('FVD requires pre-softmax features, not probabilities')
    receipt = dict(status='passed', scope='Real author model CPU forward on synthetic pixels only; no TF runtime cross-framework replication performed here',
        torch_version=torch.__version__, shape=list(actual.shape), precision=str(actual.dtype),
        repeat_max_abs=repeat_error, manual_preprocessing_max_abs=resize_error,
        forward_code_sha256=hashlib.sha256(model.code.encode()).hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()), seconds=time.monotonic() - started,
        protocol_path=str(ROOT / 'configs/fvd.json'), protocol_sha256=sha(ROOT / 'configs/fvd.json'),
        weights_path=str(ROOT / cfg['weights']), weights_sha256=cfg['weights_sha256'],
        clip_manifest_path=str(ROOT / cfg['clip_manifest']), clip_manifest_sha256=cfg['clip_manifest_sha256'],
        metadata_sha256=sha(ROOT / 'audit/fvd_metadata.json'), download_sha256=sha(ROOT / 'audit/fvd_download.json'),
        implementation_sha256=sha(__file__), manifest_code_sha256=sha(ROOT / 'code/fvd_manifest.py'),
        clips=len(clips), scenes=metadata['scenes'], logs=metadata['logs'])
    save(ROOT / 'audit/fvd_ready.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


def image_sources(labels, clips, core_audit):
    """Bind every selected PNG to the completed core evaluation records."""
    manifest = ROOT / 'data/test.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    positions = {row['pair_id']: index for index, row in enumerate(rows)}
    wanted = sorted({pair_id for clip in clips for pair_id in clip['pair_ids']})
    sources = {label: {} for label in [*labels, 'input', 'gt']}
    for label in labels:
        method = core_audit['methods'][label]
        identity = method['identity']
        if method['status'] != 'passed' or identity['manifest_sha256'] != sha(manifest):
            raise ValueError('FVD requires completed full frozen test inference')
        for pair_id in wanted:
            shard = positions[pair_id] % identity['shards']
            path = ROOT / f'runs/evaluation/test/{label}/shard_{shard:02d}/records/{pair_id}.json'
            if method['source_sha256'][str(path)] != sha(path):
                raise ValueError('Core test record changed after its complete audit')
            record = json.loads(path.read_text())
            for kind, source_label in (('prediction', label), ('input', 'input'), ('gt', 'gt')):
                image = record['images'][kind]
                expected = ROOT / f'visuals/test/{source_label}/{pair_id}.png'
                if Path(image['path']) != expected or sha(expected) != image['sha256']:
                    raise ValueError('Saved FVD image differs from audited inference')
                if pair_id in sources[source_label] and sources[source_label][pair_id] != image:
                    raise ValueError('Methods disagree on the saved input or GT image')
                sources[source_label][pair_id] = image
    return sources


def extract(label, clips, images, model, cfg, device, identity):
    import torch
    from PIL import Image
    path = ROOT / f'features/fvd/test/{label}.npz'
    receipt_path = path.with_suffix('.json')
    if path.exists() or receipt_path.exists():
        if not path.exists() or not receipt_path.exists():
            raise ValueError('Incomplete FVD feature cache')
        receipt = json.loads(receipt_path.read_text())
        if receipt['identity'] != identity or receipt['sha256'] != sha(path):
            raise ValueError('FVD feature cache identity changed')
        with np.load(path, allow_pickle=False) as stored:
            features = stored['features']
            ids = stored['clip_ids'].tolist()
        if ids != [clip['clip_id'] for clip in clips] or features.shape != (len(clips), 400) or not np.isfinite(features).all():
            raise ValueError('Invalid FVD cached feature coverage')
        return features
    features = []
    with torch.inference_mode():
        for clip in clips:
            frames = []
            for pair_id in clip['pair_ids']:
                with Image.open(images[pair_id]['path']) as image:
                    if image.mode != 'RGB' or image.size != (1024, 576) or image.format != 'PNG':
                        raise ValueError('FVD requires the frozen full-resolution RGB PNG outputs')
                    frames.append(np.asarray(image).copy())
            x = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).unsqueeze(0).contiguous().to(device=device, dtype=torch.float32)
            value = model(x, **cfg['detector_kwargs']).float().cpu().numpy()
            if value.shape != (1, 400) or not np.isfinite(value).all():
                raise ValueError('Invalid author I3D feature output')
            features.append(value[0])
    features = np.stack(features)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, features=features, clip_ids=np.array([clip['clip_id'] for clip in clips]))
    temporary.replace(path)
    save(receipt_path, dict(status='passed', identity=identity, sha256=sha(path), clips=len(clips), dimension=400))
    return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--labels', nargs='+', default=['B0', 'G_continue', 'E0', 'E1', 'mean', 'routed', 'permuted'])
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.verify:
        verify()
        return
    if not args.freeze:
        raise ValueError('FVD test pixels require the final method-family lock')
    freeze = json.loads(args.freeze.read_text())
    cfg, clips, metadata = load_protocol()
    ready = json.loads((ROOT / 'audit/fvd_ready.json').read_text())
    expected_ready = dict(status='passed', implementation_sha256=sha(__file__),
        protocol_sha256=sha(ROOT / 'configs/fvd.json'), weights_sha256=sha(ROOT / cfg['weights']),
        clip_manifest_sha256=sha(ROOT / cfg['clip_manifest']), metadata_sha256=sha(ROOT / 'audit/fvd_metadata.json'),
        manifest_code_sha256=sha(ROOT / 'code/fvd_manifest.py'), download_sha256=sha(ROOT / 'audit/fvd_download.json'))
    if any(ready.get(key) != value for key, value in expected_ready.items()):
        raise ValueError('FVD runtime differs from its pre-test CPU verification')
    if not freeze.get('method_family_locked') or freeze.get('status') != 'passed':
        raise ValueError('Final method family is not locked')
    if (freeze['test_manifest_sha256'] != sha(ROOT / 'data/test.jsonl')
            or len(set(args.labels)) != len(args.labels) or set(args.labels) != set(freeze['methods'])
            or {'input', 'gt'}.intersection(args.labels)):
        raise ValueError('FVD method or test data differs from the final family')
    if freeze.get('fvd_ready_sha256') != sha(ROOT / 'audit/fvd_ready.json'):
        raise ValueError('Test family does not bind the verified FVD protocol')
    audit_path = ROOT / 'reports/analysis/test/final/audit.json'
    audit = json.loads(audit_path.read_text())
    if audit['status'] != 'passed':
        raise ValueError('Full core test audit must pass before FVD')
    if any(audit['methods'][label]['identity'].get('freeze_sha256') != sha(args.freeze) for label in args.labels):
        raise ValueError('Audited inference belongs to a different final method-family lock')
    images = image_sources(args.labels, clips, audit)
    model = detector(cfg, args.device)
    values = {}
    for label in [*args.labels, 'input', 'gt']:
        identity = dict(label=label, freeze_sha256=sha(args.freeze), ready_sha256=sha(ROOT / 'audit/fvd_ready.json'),
                        core_audit_sha256=sha(audit_path), image_identity_sha256=hashlib.sha256(json.dumps(images[label], sort_keys=True).encode()).hexdigest())
        values[label] = extract(label, clips, images[label], model, cfg, args.device, identity)
    results = {}
    for label in [*args.labels, 'input']:
        logs = {}
        for log in sorted({clip['log'] for clip in clips}):
            indices = [index for index, clip in enumerate(clips) if clip['log'] == log]
            logs[log] = dict(clips=len(indices), fvd=frechet(values[label][indices], values['gt'][indices]))
        results[label] = dict(fvd=frechet(values[label], values['gt']), clips=len(clips), by_log=logs)
    output = dict(status='passed', metric=cfg['metric'], methods=results,
        frames=16, feature_dimension=400, clips=len(clips), scenes=metadata['scenes'], logs=metadata['logs'],
        effective_fps_range=metadata['effective_fps_range'], fps_policy=metadata['fps_policy'],
        clips_with_visible_assets=metadata['clips_with_visible_assets'], covariance=cfg['covariance'],
        scope=cfg['scope'], limitation=metadata['limitation'],
        freeze_sha256=sha(args.freeze), core_audit_sha256=sha(audit_path), ready_sha256=sha(ROOT / 'audit/fvd_ready.json'),
        protocol_sha256=sha(ROOT / 'configs/fvd.json'), clip_manifest_sha256=cfg['clip_manifest_sha256'])
    save(ROOT / 'reports/distribution/test/fvd.json', output)
    print(json.dumps(output, ensure_ascii=False))


if __name__ == '__main__':
    main()
