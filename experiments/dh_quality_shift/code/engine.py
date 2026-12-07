"""Frozen existing inference/metrics, with observed time conditions and shared crops."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
import lpips
import core

ROOT = Path('/mnt/ojc/workplace2/dh_quality_shift')
OLD = Path('/mnt/ojc/workplace2/dh_tau')
GRID = [50, 100, 175, 250, 350, 500, 750]
sha = core.sha
digest = core.digest
load_image = core.load_image
metrics = core.metrics


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


def numerical_identity():
    p = json.loads((OLD / 'audit/protocol.json').read_text())
    assert sha(OLD / 'code/core.py') == p['metric_source_sha256']
    assert sha(OLD / 'code/pix2pix_turbo_harmonizer.py') == p['wrapper_sha256']
    return dict(old_protocol_sha256=sha(OLD / 'audit/protocol.json'),
                core_sha256=sha(OLD / 'code/core.py'), wrapper_sha256=p['wrapper_sha256'],
                weights_sha256=p['weights_sha256'], engine_sha256=sha(__file__),
                worker_sha256=sha(ROOT / 'code/worker.py'), history=0, batch=1,
                statistical_plan_sha256=sha(ROOT / 'audit/statistical_plan.json'),
                preprocessing=p['preprocessing'], metric=p['metric'])


class Runner:
    def __init__(self):
        torch.set_num_threads(2)
        self.model = core.build(250)
        self.perceptual = lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
        self.event = None
        original = self.model.unet.denoise

        def denoise(*args, **kwargs):
            sigma = kwargs['sigma']
            expected = self.model.timesteps.to(dtype=kwargs['xt_B_C_T_H_W'].dtype) / 1000
            assert torch.equal(sigma, expected)
            self.event = dict(actual_sigma=sigma.detach().float().cpu().tolist(),
                              sigma_dtype=str(sigma.dtype), dit_calls=0,
                              latent_shape=list(kwargs['xt_B_C_T_H_W'].shape))
            return original(*args, **kwargs)

        def pre(module, args, kwargs):
            t = kwargs['timesteps_B_T']
            self.event['actual_dit_time'] = t.detach().float().cpu().tolist()
            self.event['dit_time_dtype'] = str(t.dtype)

        def post(*args):
            self.event['dit_calls'] += 1

        self.model.unet.denoise = denoise
        self.model.unet.dit.register_forward_pre_hook(pre, with_kwargs=True)
        self.model.unet.dit.register_forward_hook(post)

    def predict(self, source, tau):
        assert isinstance(tau, int) and 0 < tau < 1000
        self.model.timesteps.fill_(tau)
        self.model.timesteps_int = tau
        self.event = None
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = self.model(source).squeeze(2)
        torch.cuda.synchronize()
        assert self.event['dit_calls'] == 1 and torch.isfinite(pred).all()
        event = dict(self.event, tau=tau, seconds=time.perf_counter() - start,
                     peak_gpu_bytes=torch.cuda.max_memory_allocated())
        return pred, event


def rgb_bytes(pred):
    rgb = ((pred[0].detach().float().clamp(-1, 1) + 1) * 127.5).round().byte()
    return rgb.permute(1, 2, 0).cpu().numpy()


def save_rgb(rgb, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp.png')
    Image.fromarray(rgb).save(temp)
    temp.replace(path)


def projected_support(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert('L')) > 0
    ys, xs = np.nonzero(a)
    h, w = a.shape
    support = np.zeros((576, 1024), dtype=bool)
    # Conservative positive-pixel footprint projection, also retains thin masks.
    x0 = np.minimum(1023, xs * 1024 // w)
    x1 = np.minimum(1023, ((xs + 1) * 1024 + w - 1) // w - 1)
    y0 = np.minimum(575, ys * 576 // h)
    y1 = np.minimum(575, ((ys + 1) * 576 + h - 1) // h - 1)
    for yy, xx in [(y0, x0), (y0, x1), (y1, x0), (y1, x1)]:
        support[yy, xx] = True
    return support


def shared_regions(row):
    if row['experiment'] == 'A':
        return dict(background_box=None, asset_box=None, reason='A_full_image_only')
    support = np.zeros((576, 1024), dtype=bool)
    visible = np.zeros_like(support)
    refs = {}
    for version in row['versions'].values():
        for ref in version.get('support_masks', []):
            refs[ref['path']] = ref
        for kind in ('edit_envelope', 'edit_support', 'native_actor_alpha', 'unoccluded_asset_alpha'):
            if version.get(kind):
                refs[version[kind]] = dict(path=version[kind], sha256=version[kind + '_sha256'], kind=kind)
        if version.get('mask'):
            ref = dict(path=version['mask'], sha256=version['mask_sha256'], kind='mask')
            refs[ref['path']] = ref
    for ref in refs.values():
        assert sha(ref['path']) == ref['sha256'], ref['path']
        m = projected_support(ref['path'])
        support |= m
        if ref.get('kind') in ('mask', 'alpha', 'visible_alpha'):
            visible |= m
    if not refs:
        return dict(background_box=None, asset_box=None, reason='missing_edit_support')
    asset = None
    if visible.any():
        yy, xx = np.nonzero(visible)
        asset = [max(0, int(xx.min()) - 16), max(0, int(yy.min()) - 16),
                 min(1024, int(xx.max()) + 17), min(576, int(yy.max()) + 17)]
        # LPIPS spatial reductions need a sufficiently large common crop.
        for axis, limit in [(0, 1024), (1, 576)]:
            if asset[axis + 2] - asset[axis] < 64:
                lo = max(0, min(limit - 64, (asset[axis] + asset[axis + 2]) // 2 - 32))
                asset[axis], asset[axis + 2] = lo, lo + 64
        x0, y0, x1, y1 = asset
        support[y0:y1, x0:x1] = True
    support = np.asarray(Image.fromarray(support.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(33))) > 0
    candidates = []
    for y in range(0, 576, 192):
        for x in range(0, 1024, 256):
            if not support[y:y + 192, x:x + 256].any():
                candidates.append(((x + 128 - 512) ** 2 + (y + 96 - 288) ** 2, y, x))
    bg = None
    if candidates:
        _, y, x = min(candidates)
        bg = [x, y, x + 256, y + 192]
    return dict(background_box=bg, asset_box=asset, support_paths=len(refs),
                reason='union_both_versions_all_support_dilated16',
                support_fraction=float(support.mean()))


def scores(pred, gt, runner, regions):
    result = metrics(pred, gt, runner.perceptual)
    for name in ('background', 'asset'):
        box = regions.get(name + '_box')
        if box:
            x0, y0, x1, y1 = box
            values = metrics(pred[..., y0:y1, x0:x1], gt[..., y0:y1, x0:x1], runner.perceptual)
        else:
            values = {k: None for k in ('lpips', 'psnr', 'ssim')}
        result.update({name + '_' + k: v for k, v in values.items()})
    return result
