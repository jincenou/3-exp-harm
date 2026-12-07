"""Shared saved-image FID/FVD/LPIPS using existing metric libraries and FVD code.

This implements three specified metrics. It never substitutes formulas for the
other four, performs harmonizer inference, or reads method-specific old scores.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

ROOT = Path('/mnt/ojc/workplace2/dh_unified_eval')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_rows(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete journal: {path}')
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def frame_id(row):
    return f"{row['sequence_id']}/{row['frame_index']:06d}"


def sources(args, cfg):
    path = Path(cfg['manifest'])
    if sha(path) != cfg['manifest_sha256']:
        raise ValueError('Common manifest changed')
    all_rows = read_rows(path)
    step, edit = (30000, 'none') if args.family == 'gt' else (args.step, args.edit)
    rows = sorted((r for r in all_rows if r['reconstruction_step'] == step
                   and r['edit_mode'] == edit and r['frame_index'] >= cfg['burn_in']),
                  key=lambda r: (r['sequence_id'], r['frame_index']))
    if len(rows) != cfg['expected_frames_per_condition']:
        raise ValueError('Unexpected common sample coverage')
    result = []
    if args.family in ('gt', 'input'):
        role = args.family
        for row in rows:
            result.append(dict(id=frame_id(row), scene=row['scene'], log_token=row['log_token'],
                position=row['frame_index'], timestamp_us=row['timestamp_us'],
                path=row['paths'][role], sha256=row['file_sha256'][role],
                gt=row['paths']['gt'], gt_sha256=row['file_sha256']['gt']))
        return result
    method = cfg['prediction_families'][args.family]
    journals = {}
    for row in rows:
        key = row['sequence_id']
        if key not in journals:
            directory = Path(method['root']) / key / f'step{step}' / edit / args.branch
            header = json.loads((directory / 'run.json').read_text())
            summary = json.loads((directory / 'summary.json').read_text())
            if (header['model_sha256'] != method['model_sha256'] or
                    header['protocol_sha256'] != method['protocol_canonical_sha256'] or
                    header['manifest_sha256'] != method['manifest_sha256']):
                raise ValueError('Prediction source identity differs from frozen method')
            records = read_rows(directory / 'predictions.jsonl')
            if (summary['status'] != 'complete' or len(records) != summary['expected_frames'] or
                    [r['frame_index'] for r in records] != header['expected_frame_indices'] or
                    len({r['frame_index'] for r in records}) != len(records)):
                raise ValueError('Prediction branch is not fully committed')
            journals[key] = {r['frame_index']: r for r in records}
        prediction = journals[key][row['frame_index']]
        for field in ['scene', 'log_token', 'camera', 'sample_data_token', 'timestamp_us',
                      'reconstruction_step', 'edit_mode']:
            if prediction[field] != row[field]:
                raise ValueError(f'Prediction pairing differs: {field}')
        if (prediction['input']['sha256'] != row['file_sha256']['input'] or
                prediction['is_smoke_invocation'] or prediction['dit_forward_count'] != 1):
            raise ValueError('Prediction is not a matching formal one-DiT output')
        result.append(dict(id=frame_id(row), scene=row['scene'], log_token=row['log_token'],
            position=row['frame_index'], timestamp_us=row['timestamp_us'],
            path=prediction['output_path'], sha256=prediction['output_sha256'],
            gt=row['paths']['gt'], gt_sha256=row['file_sha256']['gt']))
    return result


def pixels(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Image bytes changed: {path}')
    with Image.open(path) as image:
        if image.mode != 'RGB' or image.format != 'PNG':
            raise ValueError('Only recorded RGB PNG images are accepted')
        image = image.resize((1024, 576), Image.Resampling.BILINEAR)
        return np.array(image, dtype=np.uint8, copy=True).transpose(2, 0, 1).copy()


def imported(path, name, expected):
    if sha(path) != expected:
        raise ValueError(f'Reused metric implementation changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract(args, cfg, source, target):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU metric extraction has not started')
    device = torch.device('cuda:0')
    metric = args.metric
    values, ids = [], []
    started = time.monotonic()
    runtime = {'torch': torch.__version__, 'numpy': np.__version__, 'device': torch.cuda.get_device_name(),
               'autocast': False, 'tf32': False, 'precision': 'float32', 'engineering': bool(args.limit)}
    if metric == 'fid':
        import torch_fidelity
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        c = cfg['fid']
        if torch_fidelity.__version__ != c['version'] or sha(c['weights']) != c['weights_sha256']:
            raise ValueError('FID library or weights mismatch')
        model = FeatureExtractorInceptionV3('inception-v3-compat', ['2048'],
            feature_extractor_weights_path=c['weights'], feature_extractor_internal_dtype='float32')
        model.to(device).eval().requires_grad_(False)
        selected = source[:args.limit] if args.limit else source
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            for start in range(0, len(selected), c['batch_size']):
                batch = selected[start:start+c['batch_size']]
                x = torch.from_numpy(np.stack([pixels(r['path'], r['sha256']) for r in batch])).to(device)
                y = model(x)[0]
                if y.shape != (len(batch), 2048) or y.dtype != torch.float32 or not torch.isfinite(y).all():
                    raise ValueError('Invalid Inception features')
                values.extend(y.cpu().numpy()); ids.extend(r['id'] for r in batch)
                print(json.dumps({'metric': metric, 'done': len(ids), 'total': len(selected)}), flush=True)
        runtime['library'] = {'torch_fidelity': torch_fidelity.__version__}
    elif metric == 'fvd':
        c = cfg['fvd']
        if sha(c['weights']) != c['weights_sha256'] or sha(cfg['clip_manifest']) != cfg['clip_manifest_sha256']:
            raise ValueError('FVD weights or clips changed')
        reused = imported(c['implementation'], 'shared_existing_fvd', c['implementation_sha256'])
        model = reused.detector({'weights': c['weights']}, device)
        by_id = {r['id']: r for r in source}
        clips = read_rows(cfg['clip_manifest'])
        if args.limit:
            clips = clips[:args.limit]
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            for clip in clips:
                frames = [by_id[k] for k in clip['frame_ids']]
                x = torch.from_numpy(np.stack([pixels(r['path'], r['sha256']) for r in frames])).permute(1,0,2,3)
                y = model(x.unsqueeze(0).contiguous().to(device, dtype=torch.float32), **c['detector_kwargs'])
                if y.shape != (1, 400) or not torch.isfinite(y).all():
                    raise ValueError('Invalid I3D features')
                values.append(y[0].cpu().numpy()); ids.append(clip['clip_id'])
                print(json.dumps({'metric': metric, 'done': len(ids), 'total': len(clips)}), flush=True)
    elif metric == 'lpips':
        import lpips
        calibration = Path(lpips.__file__).parent / 'weights/v0.1/vgg.pth'
        c = cfg['lpips']
        if sha(calibration) != c['calibration_sha256'] or sha(c['backbone']) != c['backbone_sha256']:
            raise ValueError('LPIPS weights mismatch')
        model = lpips.LPIPS(net='vgg', version='0.1', spatial=False, model_path=str(calibration))
        model.to(device).eval().requires_grad_(False)
        selected = source[:args.limit] if args.limit else source
        rows = []
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            for r in selected:
                a = torch.from_numpy(pixels(r['path'], r['sha256'])).unsqueeze(0).to(device).float()/127.5-1
                b = torch.from_numpy(pixels(r['gt'], r['gt_sha256'])).unsqueeze(0).to(device).float()/127.5-1
                value = float(model(a, b).item())
                if not math.isfinite(value):
                    raise ValueError('Nonfinite LPIPS')
                rows.append({**r, 'lpips': value}); values.append(value); ids.append(r['id'])
                if len(ids) % 50 == 0 or len(ids) == len(selected):
                    print(json.dumps({'metric': metric, 'done': len(ids), 'total': len(selected)}), flush=True)
        save(target / 'per_frame.json', rows)
    else:
        raise ValueError('This entry point implements only the three specified resolved metrics')
    array = np.asarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError('Invalid output array')
    temporary = target / 'values.npz.tmp'
    with temporary.open('wb') as stream:
        np.savez(stream, values=array, ids=np.asarray(ids))
    temporary.replace(target/'values.npz')
    runtime.update(seconds=time.monotonic()-started, count=len(ids), shape=list(array.shape),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT/'configs/core_metrics_v1.json')
    parser.add_argument('--family', choices=['gt','input','official','trained'], required=True)
    parser.add_argument('--branch', choices=['A0','A1','A2','A3'], default='A3')
    parser.add_argument('--step', type=int, choices=[5000,30000], default=30000)
    parser.add_argument('--edit', choices=['none','multi'], default='multi')
    parser.add_argument('--metric', choices=['fid','fvd','lpips'], required=True)
    parser.add_argument('--limit', type=int, default=0, help='Engineering only; FVD counts clips, other metrics count frames')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('limit must be nonnegative')
    cfg = json.loads(args.protocol.read_text())
    if cfg['code_sha256'] != sha(__file__):
        raise ValueError('Metric entry point differs from frozen protocol')
    source = sources(args, cfg)
    label = 'gt' if args.family == 'gt' else f'{args.family}_{args.branch}_step{args.step}_{args.edit}'
    target = ROOT / ('engineering' if args.limit else 'results') / label / args.metric
    target.mkdir(parents=True, exist_ok=True)
    identity = dict(protocol_sha256=sha(args.protocol), code_sha256=sha(__file__), family=args.family,
        branch=None if args.family=='gt' else args.branch, step=None if args.family=='gt' else args.step,
        edit=None if args.family=='gt' else args.edit, metric=args.metric, limit=args.limit,
        sources_sha256=digest(source), protocol_is_complete_seven_metric_system=False)
    with (target/'.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = target/'receipt.json'
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old['identity'] != identity or old['output_sha256'] != sha(target/'values.npz'):
                raise ValueError('Existing metric cache differs')
            print(json.dumps({'status':'reused_verified_cache','path':str(target)})); return
        save(target/'sources.json', source)
        save(target/'identity.json', identity)
        runtime = extract(args, cfg, source, target)
        save(receipt, dict(status='complete', identity=identity, runtime=runtime,
            output_sha256=sha(target/'values.npz'), sources_file_sha256=sha(target/'sources.json'),
            per_frame_sha256=sha(target/'per_frame.json') if args.metric=='lpips' else None))
        print(json.dumps({'status':'complete','metric':args.metric,'target':str(target),**runtime}),flush=True)


if __name__ == '__main__':
    main()
