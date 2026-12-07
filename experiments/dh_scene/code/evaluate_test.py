"""Frozen paired inference with complete, hash-bound PNG exports for distribution metrics.

Copied from evaluate.py; the model, precision, losses used as metrics and one-DiT
prediction path are unchanged. FID/KID/FVD consume PNGs in separate processes.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import lpips
import numpy as np
from PIL import Image
import torch
from torchmetrics.functional.image import structural_similarity_index_measure

from adapters import load_adapter, load_bank, set_route
from model import ROOT, Pairs, build, read_rows, save_json, sha


def scores(prediction, target, perceptual):
    prediction, target = prediction.float().clamp(-1, 1), target.float()
    error = ((prediction - target) / 2).square().mean()
    return dict(lpips=float(perceptual(prediction, target).mean()),
                psnr=float(-10 * torch.log10(error.clamp_min(1e-12))),
                ssim=float(structural_similarity_index_measure(
                    (prediction + 1) / 2, (target + 1) / 2, data_range=1.0)))


def asset_box(row):
    with Image.open(row['mask']) as image:
        mask = np.asarray(image.convert('L').resize((1024, 576), Image.Resampling.NEAREST)) > 0
    yy, xx = np.where(mask)
    if not len(xx):
        return None
    cx, cy = (xx.min() + xx.max() + 1) / 2, (yy.min() + yy.max() + 1) / 2
    width, height = max(int(xx.max() - xx.min() + 33), 64), max(int(yy.max() - yy.min() + 33), 64)
    width, height = min(width, 1024), min(height, 576)
    x0, y0 = max(0, min(1024 - width, int(cx - width / 2))), max(0, min(576 - height, int(cy - height / 2)))
    return [x0, y0, x0 + width, y0 + height]


def save_rgb(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = ((tensor.detach().float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    # Concurrent containers can all have PID 1. Exclusive creation gives each
    # writer its own file on the destination filesystem before atomic publish.
    descriptor, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            Image.fromarray(array).save(stream, format='PNG')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fixed_visual_ids(rows):
    """Four deterministic edited and two unedited examples per scene, before scores."""
    chosen = set()
    for scene in sorted({row['scene'] for row in rows}):
        for edited, count in ((True, 4), (False, 2)):
            candidates = sorted(row['pair_id'] for row in rows if row['scene'] == scene and row['edited'] == edited)
            if candidates:
                chosen.update(candidates[int(index)] for index in np.linspace(0, len(candidates) - 1, min(count, len(candidates))))
    return chosen


def image_paths(split, label, pair_id):
    return {kind: (ROOT / 'visuals' / split / directory / f'{pair_id}.png').resolve()
            for kind, directory in (('prediction', label), ('input', 'input'), ('gt', 'gt'))}


def verify_images(record, expected):
    """Reject altered images; a missing exported image may be reconstructed."""
    if set(record.get('images', {})) != set(expected):
        raise ValueError('Saved row is missing its complete PNG identity')
    missing = False
    for kind, path in expected.items():
        item = record['images'][kind]
        if item['path'] != str(path) or len(item['sha256']) != 64:
            raise ValueError('Saved PNG path or SHA identity differs')
        if not path.is_file():
            missing = True
        elif sha(path) != item['sha256']:
            raise ValueError(f'Saved PNG checksum differs: {path}')
    return not missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/base.json')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--split', choices=['val', 'test', 'engineering'], required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--bank', type=Path, nargs='+')
    parser.add_argument('--mode', choices=['single', 'fixed', 'mean', 'routed', 'permuted'], default='single')
    parser.add_argument('--expert', type=int, default=0)
    parser.add_argument('--router', type=Path)
    parser.add_argument('--assignments', type=Path)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--image-protocol', type=Path, default=ROOT / 'configs/distribution.json')
    args = parser.parse_args()
    protocol = json.loads(args.image_protocol.read_text())
    exported = protocol['image_export']
    if (protocol['schema'] != 1 or exported['format'] != 'PNG' or exported['color'] != 'RGB'
            or exported['dtype'] != 'uint8' or exported['shape_hwc'] != [576, 1024, 3]
            or exported['quantization'] != 'round((clamp(tensor.float(), -1, 1) + 1) * 127.5)'
            or not exported['lossless'] or not exported['retain_all_predictions']):
        raise ValueError('Frozen PNG protocol differs from the implemented export')
    if not 0 <= args.shard < args.shards:
        raise ValueError('Invalid shard number')
    if args.split == 'test':
        if not args.freeze:
            raise ValueError('Test evaluation requires a locked method-family file')
        frozen = json.loads(args.freeze.read_text())
        if not isinstance(frozen['methods'], dict) or frozen['test_manifest_sha256'] != sha(args.manifest) or args.label not in frozen['methods']:
            raise ValueError('Test manifest or method differs from frozen evaluation family')
    if args.limit and args.split != 'engineering':
        raise ValueError('A limited run is engineering only')
    if args.bank and args.checkpoint:
        raise ValueError('Choose single checkpoint or expert bank')
    if args.bank and args.mode == 'single':
        raise ValueError('Expert banks require explicit fixed, mean or input routing mode')
    if args.mode != 'single' and not args.bank:
        raise ValueError('This routing mode requires an expert bank')
    cfg = json.loads(args.config.read_text())
    rows = read_rows(args.manifest)
    selected = rows[args.shard::args.shards]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        raise ValueError('Empty evaluation shard')
    output = ROOT / 'runs/evaluation' / args.split / args.label / f'shard_{args.shard:02d}'
    records = output / 'records'
    records.mkdir(parents=True, exist_ok=True)
    identity = dict(manifest_sha256=sha(args.manifest), config_sha256=sha(args.config),
                    checkpoint_sha256=sha(args.checkpoint) if args.checkpoint else None,
                    bank_sha256=[sha(path) for path in args.bank] if args.bank else None,
                    router_sha256=sha(args.router) if args.router else None,
                    freeze_sha256=sha(args.freeze) if args.freeze else None,
                    assignments_sha256=sha(args.assignments) if args.assignments else None,
                    mode=args.mode, expert=args.expert, label=args.label, split=args.split,
                    shard=args.shard, shards=args.shards, limit=args.limit,
                    evaluator_sha256=sha(__file__),
                    image_protocol_sha256=sha(args.image_protocol),
                    image_protocol_path=str(args.image_protocol.resolve()),
                    manifest_path=str(args.manifest.resolve()), config_path=str(args.config.resolve()),
                    checkpoint_path=str(args.checkpoint.resolve()) if args.checkpoint else None,
                    bank_paths=[str(path.resolve()) for path in args.bank] if args.bank else None,
                    router_path=str(args.router.resolve()) if args.router else None,
                    assignments_path=str(args.assignments.resolve()) if args.assignments else None,
                    implementation_sha256={name: sha(ROOT / 'code' / name) for name in
                                           ('model.py', 'adapters.py', 'routing.py', 'features.py', 'pix2pix_turbo_harmonizer.py')})
    method_keys = ('config_sha256', 'checkpoint_sha256', 'bank_sha256', 'router_sha256',
                   'assignments_sha256', 'mode', 'expert', 'evaluator_sha256', 'implementation_sha256',
                   'image_protocol_sha256')
    if args.split == 'test':
        expected_method = frozen['methods'][args.label]
        if {key: identity[key] for key in method_keys} != expected_method:
            raise ValueError('Method weights or inference settings differ from locked test family')
    common_identity = {key: value for key, value in identity.items() if key != 'shard'}
    record_identity = hashlib.sha256(json.dumps(common_identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (output / 'identity.json').exists() and json.loads((output / 'identity.json').read_text()) != identity:
        raise ValueError('Evaluation identity changed; an existing run cannot be reused')
    save_json(output / 'identity.json', identity)
    group_map = {}
    if args.assignments:
        group_map = {row['pair_id']: int(row['group']) for row in read_rows(args.assignments)}
        if not {row['pair_id'] for row in selected}.issubset(group_map):
            raise ValueError('Missing condition group assignments')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False) if args.checkpoint else None
    rank = state['identity']['rank'] if state else cfg['rank']
    torch.set_num_threads(4)
    model, modules = build(cfg, rank=rank, with_adapter=bool(state or args.bank))
    if state:
        if state['identity']['config_sha256'] != sha(args.config):
            raise ValueError('Checkpoint belongs to a different experiment configuration')
        load_adapter(model, state['adapter'])
    if args.bank:
        bank = [torch.load(path, map_location='cpu', weights_only=False) for path in args.bank]
        if any(item['identity']['config_sha256'] != sha(args.config) for item in bank):
            raise ValueError('Expert bank configuration mismatch')
        if len({item['identity']['init_sha256'] for item in bank}) != 1:
            raise ValueError('Experts do not share one common adaptation checkpoint')
        load_bank(model, [item['adapter'] for item in bank])
        if args.mode == 'mean':
            set_route(model, weights=[1 / len(bank)] * len(bank))
        else:
            set_route(model, index=args.expert)
    model.eval().requires_grad_(False)
    router = None
    if args.mode in ('routed', 'permuted'):
        if not args.router:
            raise ValueError('Live input routing needs frozen representation/centroids')
        from routing import ImageRouter
        router = ImageRouter(args.router, model, len(args.bank), permuted=args.mode == 'permuted')
    perceptual = lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    dataset = Pairs(selected)
    calls = [0]
    def count(*unused):
        calls[0] += 1
    hook = model.unet.dit.register_forward_hook(count)
    with torch.inference_mode():
        first = dataset[0]['source'][None].cuda().to(torch.bfloat16)
        for _ in range(3):
            if router:
                router.prepare(selected[0]['input'])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                model(first)
        torch.cuda.synchronize()
        for index, row in enumerate(selected):
            record_path = records / (row['pair_id'] + '.json')
            paths = image_paths(args.split, args.label, row['pair_id'])
            existing = None
            if record_path.exists():
                existing = json.loads(record_path.read_text())
                if existing['pair_id'] != row['pair_id'] or existing['dit_calls'] != 1 or existing['run_identity_sha256'] != record_identity:
                    raise ValueError('Invalid saved evaluation record')
                for key in ('scene', 'log', 'camera', 'exposure_key', 'edited', 'source_version'):
                    if existing[key] != row[key]:
                        raise ValueError(f'Saved metadata differs: {key}')
                for key in ('lpips', 'psnr', 'ssim', 'input_lpips', 'input_psnr', 'input_ssim', 'seconds'):
                    if not math.isfinite(existing[key]):
                        raise ValueError(f'Nonfinite saved metric: {key}')
                for key in ('asset_lpips', 'asset_psnr', 'asset_ssim'):
                    if (existing['roi'] is None) != (existing[key] is None):
                        raise ValueError('Saved asset visibility and metrics differ')
                    if existing[key] is not None and not math.isfinite(existing[key]):
                        raise ValueError(f'Nonfinite saved asset metric: {key}')
                if verify_images(existing, paths):
                    continue
            sample = dataset[index]
            source = sample['source'][None].cuda().to(torch.bfloat16)
            target = sample['target'][None].cuda()
            calls[0] = 0
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            if router:
                router.prepare(row['input'])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = model(source).squeeze(2)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            if calls[0] != 1 or not torch.isfinite(prediction).all():
                raise RuntimeError('Prediction must be finite and use exactly one DiT')
            result = dict(pair_id=row['pair_id'], run_identity_sha256=record_identity,
                          scene=row['scene'], log=row['log'], camera=row['camera'],
                          exposure_key=row['exposure_key'], edited=row['edited'], source_version=row['source_version'],
                          condition_label=row.get('condition_label'), group=group_map.get(row['pair_id']),
                          selected_expert=router.last_index if router else args.expert if args.bank and args.mode == 'fixed' else None,
                          seconds=seconds, peak_gpu_bytes=peak, dit_calls=calls[0], **scores(prediction, target, perceptual))
            result.update({'input_' + name: value for name, value in scores(source.squeeze(2), target, perceptual).items()})
            box = asset_box(row)
            result['roi'] = box
            result['asset_visible'] = box is not None
            if box:
                x0, y0, x1, y1 = box
                result.update({'asset_' + name: value for name, value in scores(
                    prediction[..., y0:y1, x0:x1], target[..., y0:y1, x0:x1], perceptual).items()})
            else:
                result.update(asset_lpips=None, asset_psnr=None, asset_ssim=None)
            for kind, tensor in (('prediction', prediction[0]), ('input', source[0, :, 0]), ('gt', target[0])):
                save_rgb(tensor, paths[kind])
            result['images'] = {kind: dict(path=str(path), sha256=sha(path)) for kind, path in paths.items()}
            if existing is not None:
                # Reconstruct missing bytes only under the original row identity.
                if result['images'] != existing['images']:
                    raise ValueError('Reconstructed PNG differs from its previously saved hash')
                for key in ('lpips', 'psnr', 'ssim', 'input_lpips', 'input_psnr', 'input_ssim',
                            'asset_lpips', 'asset_psnr', 'asset_ssim', 'roi'):
                    if result[key] != existing[key]:
                        raise ValueError(f'Reconstructed prediction changes saved metric: {key}')
                result = existing
            save_json(record_path, result)
            if (index + 1) % 25 == 0 or index == 0:
                save_json(output / 'status.json', dict(status='running', done=index + 1, total=len(selected),
                                                      seconds=seconds, peak_gpu_bytes=peak))
                print(json.dumps(dict(label=args.label, shard=args.shard, done=index + 1, total=len(selected))), flush=True)
    hook.remove()
    observed = [json.loads((records / (row['pair_id'] + '.json')).read_text()) for row in selected]
    with (output / 'per_image.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(observed[0]))
        writer.writeheader()
        writer.writerows(observed)
    save_json(output / 'status.json', dict(status='complete', done=len(observed), total=len(selected),
                                          max_dit_calls=max(row['dit_calls'] for row in observed),
                                          gpu=str(torch.cuda.get_device_properties(0).uuid),
                                          all_images_exported=True, image_protocol_sha256=sha(args.image_protocol),
                                          timing='VAE + single DiT + live condition encoder/selector when used; image loading for condition encoder included, restoration input loading and metrics excluded',
                                          roi='visible-asset union bbox with fixed padding; this is not a semantic background mask'))


if __name__ == '__main__':
    main()
