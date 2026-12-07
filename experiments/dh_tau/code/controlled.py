"""Matched-content existing step5000 inputs: frozen, single-pass tau scan.

The production version is reused only through hash-verified main results.
This module's metadata helpers are CPU/stdlib-only; model imports are in main.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
GRID = [50, 100, 175, 250, 350, 500, 750]
VERSIONS = ['production', 'step5000']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def load_manifest():
    path = ROOT / 'audit/controlled_manifest.jsonl'
    plan = read(ROOT / 'audit/controlled_plan.json')
    if sha(path) != plan['manifest_sha256'] or plan['grid'] != GRID:
        raise RuntimeError('Controlled manifest or locked grid changed')
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) != plan['count'] or len({r['id'] for r in records}) != len(records):
        raise RuntimeError('Wrong controlled cohort count or repeated source IDs')
    for split, count in plan['split_counts'].items():
        if sum(r['split'] == split for r in records) != count:
            raise RuntimeError('Wrong controlled split counts')
    return records, plan


def main_identity(split, tau):
    return dict(protocol_sha256=sha(ROOT / 'audit/protocol.json'),
                manifest_sha256=sha(ROOT / 'audit' / f'{split}.jsonl'),
                core_sha256=sha(ROOT / 'code/core.py'), scan_sha256=sha(ROOT / 'code/scan.py'),
                tau=int(tau), protocol='single_history0')


def controlled_identity(split, tau):
    identity = dict(protocol='controlled_single_history0_step5000', split=split, tau=int(tau),
                    protocol_sha256=sha(ROOT / 'audit/protocol.json'),
                    smoke_sha256=sha(ROOT / 'audit/smoke.json'),
                    core_sha256=sha(ROOT / 'code/core.py'), worker_sha256=sha(ROOT / 'code/controlled.py'),
                    controlled_manifest_sha256=sha(ROOT / 'audit/controlled_manifest.jsonl'),
                    controlled_plan_sha256=sha(ROOT / 'audit/controlled_plan.json'),
                    main_manifest_sha256=sha(ROOT / 'audit' / f'{split}.jsonl'),
                    main_selection_sha256=sha(ROOT / 'audit/selection.json'),
                    render_version='step5000/replay_v1', history_frames=0)
    if split == 'test':
        identity['controlled_selection_sha256'] = sha(ROOT / 'audit/controlled_selection.json')
    return identity


def output_dir(split, tau):
    return ROOT / 'runs/controlled/step5000' / split / f'tau_{tau}'


def verify_sources(record, primary_manifest):
    original = primary_manifest[record['id']]
    if record['edited'] or original['edited'] or not record['both_versions_input_equals_target'] or not record['same_gt_hash']:
        raise RuntimeError('Controlled inputs must be unedited and share exact GT')
    for key in ['scene', 'camera', 'timestamp_us', 'sample_data_token']:
        if record[key] != original[key]:
            raise RuntimeError(f'Controlled view differs on {key}')
    for version in [record, record['primary']]:
        if version['files']['input']['sha256'] != version['files']['target']['sha256']:
            raise RuntimeError('Controlled source not byte-identical to unedited render')
        for key in ['input', 'gt']:
            if sha(version['paths'][key]) != version['files'][key]['sha256']:
                raise RuntimeError(f'Controlled source checksum mismatch: {version["paths"][key]}')
    for key in ['input', 'gt']:
        if record['primary']['files'][key]['sha256'] != original['files'][key]['sha256']:
            raise RuntimeError('Controlled primary source differs from main manifest')
    if record['files']['gt']['sha256'] != record['primary']['files']['gt']['sha256']:
        raise RuntimeError('Controlled versions do not share target pixels')


def verify_nominal(record, tau):
    split, sample_id = record['split'], record['id']
    directory = ROOT / 'runs/single' / split / f'tau_{tau}'
    identity = main_identity(split, tau)
    if read(directory / 'identity.json') != identity:
        raise RuntimeError(f'Nominal source identity mismatch: {directory}')
    row = read(directory / 'rows' / f'{sample_id}.json')
    image = directory / 'images' / f'{sample_id}.png'
    if (row['identity_sha256'] != digest(identity) or row['id'] != sample_id or row['tau'] != tau
            or row['protocol'] != 'single_history0' or row['dit_calls'] != 1
            or row['scene'] != record['scene'] or row['camera'] != record['camera']
            or row.get('edited') is not False or row['image_sha256'] != sha(image)):
        raise RuntimeError(f'Nominal row/image mismatch: {directory} {sample_id}')
    if not all(math.isfinite(row[k]) for k in ['lpips', 'psnr', 'ssim', 'input_lpips', 'input_psnr', 'input_ssim']):
        raise RuntimeError('Invalid nominal metrics')
    return row, image


def verify_controlled(record, tau):
    directory = output_dir(record['split'], tau)
    identity = controlled_identity(record['split'], tau)
    if read(directory / 'identity.json') != identity:
        raise RuntimeError(f'Controlled identity mismatch: {directory}')
    row = read(directory / 'rows' / f'{record["id"]}.json')
    image = directory / 'images' / f'{record["id"]}.png'
    if (row['identity_sha256'] != digest(identity) or row['id'] != record['id'] or row['tau'] != tau
            or row['scene'] != record['scene'] or row['camera'] != record['camera'] or row['split'] != record['split']
            or row['source_input_sha256'] != record['files']['input']['sha256']
            or row['gt_sha256'] != record['files']['gt']['sha256']
            or row['dit_calls'] != 1 or row['image_sha256'] != sha(image)
            or row['protocol'] != identity['protocol']):
        raise RuntimeError(f'Controlled row/image mismatch: {directory} {record["id"]}')
    live = row['live_time']
    if (live['tau'] != tau or live['dit_calls'] != 1 or live['sigma_verified'] is not True
            or live['time_verified'] is not True):
        raise RuntimeError('Controlled prediction has invalid live timestep evidence')
    reference = next(event for event in read(ROOT / 'audit/smoke.json')['events'] if event['tau'] == tau)
    for key in ['sigma_actual', 'sigma_dtype', 'dit_time_actual', 'dit_time_dtype']:
        if live.get(key) != reference[key]:
            raise RuntimeError(f'Controlled live timestep differs from accepted single-frame BF16 wiring: {key}')
    if not all(math.isfinite(row[k]) for k in ['lpips', 'psnr', 'ssim', 'input_lpips', 'input_psnr', 'input_ssim']):
        raise RuntimeError('Invalid controlled metrics')
    return row, image


def selection_provenance():
    return {name: sha(ROOT / path) for name, path in {
        'manifest_sha256': 'audit/controlled_manifest.jsonl', 'plan_sha256': 'audit/controlled_plan.json',
        'protocol_sha256': 'audit/protocol.json', 'worker_sha256': 'code/controlled.py',
        'smoke_sha256': 'audit/smoke.json',
        'core_sha256': 'code/core.py', 'main_selection_sha256': 'audit/selection.json',
        'analysis_sha256': 'code/analyze_controlled.py'}.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required=True, choices=['val', 'test'])
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError('Invalid shard index/count')
    records, plan = load_manifest()
    main_selection = read(ROOT / 'audit/selection.json')
    if not main_selection:
        raise RuntimeError('Main validation selection must precede supplemental inference')
    if args.split == 'test':
        selection = read(ROOT / 'audit/controlled_selection.json')
        if selection.get('status') != 'locked' or selection.get('grid') != GRID or selection.get('identity') != selection_provenance():
            raise RuntimeError('Controlled test requires current locked matched-validation selection')
    protocol = read(ROOT / 'audit/protocol.json')
    smoke = read(ROOT / 'audit/smoke.json')
    if smoke['status'] != 'passed' or smoke['protocol_sha256'] != sha(ROOT / 'audit/protocol.json'):
        raise RuntimeError('Primary engineering validation identity mismatch')
    if sha(ROOT / 'code/core.py') != protocol['metric_source_sha256'] or sha(protocol['model_weights']) != protocol['weights_sha256']:
        raise RuntimeError('Model/metric identity changed')
    if sha(ROOT / 'code/pix2pix_turbo_harmonizer.py') != protocol['wrapper_sha256']:
        raise RuntimeError('Model wrapper identity changed')
    selected = [r for r in records if r['split'] == args.split][args.shard_index::args.shard_count]
    if not selected:
        raise ValueError('Empty controlled shard')
    primary_manifest = {r['exposure_id']: r for r in map(json.loads, (ROOT / 'audit' / f'{args.split}.jsonl').read_text().splitlines())}
    base = ROOT / 'runs/controlled/step5000' / args.split
    base.mkdir(parents=True, exist_ok=True)
    with (base / 'identity.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for tau in GRID:
            directory = output_dir(args.split, tau)
            (directory / 'rows').mkdir(parents=True, exist_ok=True)
            (directory / 'images').mkdir(exist_ok=True)
            path = directory / 'identity.json'
            identity = controlled_identity(args.split, tau)
            if path.exists() and read(path) != identity:
                raise RuntimeError(f'Stale controlled identity: {path}')
            save(path, identity)
    todo = []
    nominal_provenance = []
    for record in selected:
        verify_sources(record, primary_manifest)
        pending = []
        for tau in GRID:
            nominal, image = verify_nominal(record, tau)
            nominal_provenance.append({'id': record['id'], 'tau': tau, 'identity_sha256': nominal['identity_sha256'],
                                       'image': str(image), 'image_sha256': nominal['image_sha256']})
            path = output_dir(args.split, tau) / 'rows' / f'{record["id"]}.json'
            if path.exists():
                verify_controlled(record, tau)
            else:
                pending.append(tau)
        if pending:
            todo.append((record, pending))
    save(base / f'nominal_reuse_{args.shard_index}_{args.shard_count}.json', nominal_provenance)
    if todo:
        import inspect
        import torch
        import lpips
        from core import build, set_tau, load_image, save_image, metrics
        torch.set_num_threads(4)
        model = build(250)
        if any(p.requires_grad for p in model.parameters()):
            raise RuntimeError('Controlled model must remain fully frozen')
        perceptual = lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
        live = {}
        original_denoise = model.unet.denoise

        def denoise(*positional, **kwargs):
            sigma = kwargs['sigma']
            expected = model.timesteps.to(dtype=kwargs['xt_B_C_T_H_W'].dtype) / 1000
            if not torch.equal(sigma, expected) or not torch.all(model.timesteps == model.timesteps_int):
                raise RuntimeError('Observed sigma differs from requested timestep')
            live.update(tau=model.timesteps_int, sigma_actual=sigma.detach().float().cpu().tolist(),
                        sigma_dtype=str(sigma.dtype), sigma_verified=True,
                        latent_shape=list(kwargs['xt_B_C_T_H_W'].shape), dit_calls=0)
            result = original_denoise(*positional, **kwargs)
            if live['dit_calls'] != 1 or not live.get('time_verified'):
                raise RuntimeError('Invalid actual DiT timing/call count')
            return result

        def pre(module, positional, kwargs):
            bound = inspect.signature(module.forward).bind(*positional, **kwargs)
            times = bound.arguments['timesteps_B_T']
            actual = times.detach().float().cpu()
            sigma = torch.tensor(live['sigma_actual']).float()
            expected = sigma / (1 + sigma)
            if not torch.isfinite(actual).all() or (actual.flatten() - expected.flatten()).abs().max() >= .003:
                raise RuntimeError('Actual DiT time does not match rectified-flow mapping')
            live.update(dit_time_actual=actual.tolist(), dit_time_dtype=str(times.dtype), time_verified=True)

        def post(*unused):
            live['dit_calls'] += 1

        model.unet.denoise = denoise
        model.unet.dit.register_forward_pre_hook(pre, with_kwargs=True)
        model.unet.dit.register_forward_hook(post)
        with torch.inference_mode():
            for record, taus in todo:
                source_float = load_image(record['paths']['input'])[None].cuda()
                source = source_float[:, :, None].to(torch.bfloat16)
                gt = load_image(record['paths']['gt'])[None].cuda()
                input_scores = metrics(source_float, gt, perceptual)
                for tau in taus:
                    live.clear()
                    set_tau(model, tau)
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        pred = model(source).squeeze(2)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if not torch.isfinite(pred).all() or live['dit_calls'] != 1:
                        raise RuntimeError('Invalid controlled output')
                    peak = torch.cuda.max_memory_allocated()
                    row = {'id': record['id'], 'variant_pair_id': record['variant_pair_id'], 'split': args.split,
                           'scene': record['scene'], 'camera': record['camera'], 'timestamp_us': record['timestamp_us'],
                           'tau': tau, 'stage_id': 'step5000', 'render_version': record['render_version'],
                           'protocol': 'controlled_single_history0_step5000', 'edited': False,
                           'identity_sha256': digest(controlled_identity(args.split, tau)),
                           'source_input_sha256': record['files']['input']['sha256'], 'gt_sha256': record['files']['gt']['sha256'],
                           'live_time': dict(live), 'dit_calls': live['dit_calls'], 'seconds': elapsed,
                           'peak_gpu_bytes': peak, **metrics(pred, gt, perceptual),
                           **{'input_' + k: v for k, v in input_scores.items()}}
                    directory = output_dir(args.split, tau)
                    image = directory / 'images' / f'{record["id"]}.png'
                    save_image(pred[0], image)
                    row['image_sha256'] = sha(image)
                    save(directory / 'rows' / f'{record["id"]}.json', row)
                print(json.dumps({'split': args.split, 'id': record['id'], 'completed_taus': taus}), flush=True)
    save(base / f'complete_{args.shard_index}_{args.shard_count}.json',
         {'status': 'complete', 'frames': len(selected), 'tau_count': len(GRID),
          'ids': [r['id'] for r in selected], 'identity': {str(t): digest(controlled_identity(args.split, t)) for t in GRID}})


if __name__ == '__main__':
    main()
