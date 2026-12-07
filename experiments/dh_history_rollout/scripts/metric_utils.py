"""Shared, explicit metrics for the frozen history-source experiment.

All image tensors are float32 RGB in [0, 1], BCHW. A flow field at a pixel
specifies the displacement to the source image sampled by ``warp``. No learned
model is downloaded implicitly. Run ``python metric_utils.py`` for numerical
checks using synthetic images (no research/test data and no pretrained model).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def rgb(path, size=(1024, 576), device="cpu"):
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32).copy()
    return torch.from_numpy(a).permute(2, 0, 1)[None].to(device) / 255.0


def mask_support(path, size=(1024, 576), device="cpu"):
    """Conservatively retain every nonzero source pixel when downsampling."""
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim != 2:
        raise ValueError(f"Expected a single-channel mask: {path}")
    # BOX on float binary mask retains small support; >0 after reduction.
    a = np.asarray(Image.fromarray((a > 0).astype(np.float32)).resize(size, Image.Resampling.BOX)).copy()
    return torch.from_numpy(a > 0).to(device)


def dilate(mask, radius):
    if radius == 0:
        return mask.clone()
    return F.max_pool2d(mask.float()[None, None], 2 * radius + 1, 1, radius)[0, 0] > 0


def masked_mean(value, mask):
    count = int(mask.sum().item())
    return float(value[mask].mean().item()) if count else None


def ssim_map(a, b):
    """RGB mean SSIM, Gaussian 11x11 sigma=1.5, population covariance.

    Returns a valid-center map of shape H-10,W-10. Data range=1, K1=.01,
    K2=.03. Border centers lacking an entire window are excluded, not padded.
    """
    if a.shape != b.shape or a.shape[0:2] != (1, 3):
        raise ValueError("SSIM expects matching 1x3xHxW images")
    if min(a.shape[-2:]) < 11:
        raise ValueError("SSIM requires image dimensions >=11")
    x = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    g = torch.exp(-x.square() / (2 * 1.5**2))
    g /= g.sum()
    k = (g[:, None] * g[None, :])[None, None].expand(3, 1, 11, 11)
    mu_a, mu_b = F.conv2d(a, k, groups=3), F.conv2d(b, k, groups=3)
    var_a = (F.conv2d(a * a, k, groups=3) - mu_a.square()).clamp_min(0)
    var_b = (F.conv2d(b * b, k, groups=3) - mu_b.square()).clamp_min(0)
    cov = F.conv2d(a * b, k, groups=3) - mu_a * mu_b
    value = ((2 * mu_a * mu_b + .01**2) * (2 * cov + .03**2)) / (
        (mu_a.square() + mu_b.square() + .01**2) * (var_a + var_b + .03**2))
    return value[0].mean(0)


def lpips_scalar_and_map(model, a, b):
    """Standard LPIPS scalar plus spatial diagnostics from the same forward.

    The scalar is the package's spatial=False result. The map sums bilinearly
    upsampled calibrated layer responses, matching spatial=True. Its masked
    means are named lpips_spatial and are never substituted for the scalar.
    """
    if model.spatial or not model.lpips or model.training:
        raise ValueError("Require calibrated LPIPS in eval(), spatial=False")
    maps = []
    handles = [layer.register_forward_hook(lambda module, args, out: maps.append(out)) for layer in model.lins]
    try:
        scalar = float(model(a * 2 - 1, b * 2 - 1).item())
    finally:
        for h in handles:
            h.remove()
    if len(maps) != model.L:
        raise RuntimeError("LPIPS implementation changed: unexpected linear-layer calls")
    spatial = sum(F.interpolate(m, size=a.shape[-2:], mode="bilinear", align_corners=False) for m in maps)
    return scalar, spatial[0, 0]


def quality_metrics(pred, gt, regions, perceptual=None):
    if pred.shape != gt.shape or pred.shape[:2] != (1, 3):
        raise ValueError("Expected matching 1x3xHxW RGB")
    if not torch.isfinite(pred).all() or not torch.isfinite(gt).all():
        raise ValueError("Nonfinite RGB")
    error = pred - gt
    sq = error.square()[0].mean(0)
    absolute = error.abs()[0].mean(0)
    smap = ssim_map(pred, gt)
    scalar, pmap = lpips_scalar_and_map(perceptual, pred, gt) if perceptual is not None else (None, None)
    result = {}
    for name, mask in regions.items():
        if mask is None:
            result[name] = {"available": False, "reason": "missing_reliable_semantic_mask"}
            continue
        n = int(mask.sum().item())
        mse = masked_mean(sq, mask)
        # Perfect equality has PSNR infinity. Encode it without invalid JSON.
        psnr = -10 * math.log10(mse) if mse is not None and mse > 0 else None
        item = dict(available=n > 0, pixels=n, fraction=float(mask.float().mean()), mse=mse,
                    psnr=psnr, psnr_is_infinite=(mse == 0) if mse is not None else False,
                    mae=masked_mean(absolute, mask), ssim=masked_mean(smap, mask[5:-5, 5:-5]),
                    ssim_center_pixels=int(mask[5:-5, 5:-5].sum()),
                    lpips_spatial=masked_mean(pmap, mask) if pmap is not None else None)
        if name == "full":
            item["lpips"] = scalar
        item["pred_rgb_mean"] = [masked_mean(pred[0, c], mask) for c in range(3)]
        item["gt_rgb_mean"] = [masked_mean(gt[0, c], mask) for c in range(3)]
        # Finite differences give an explicit texture/edge discrepancy proxy.
        dx = (pred[..., 1:] - pred[..., :-1]) - (gt[..., 1:] - gt[..., :-1])
        dy = (pred[..., 1:, :] - pred[..., :-1, :]) - (gt[..., 1:, :] - gt[..., :-1, :])
        item["gradient_x_mae"] = masked_mean(dx[0].abs().mean(0), mask[:, 1:] & mask[:, :-1])
        item["gradient_y_mae"] = masked_mean(dy[0].abs().mean(0), mask[1:] & mask[:-1])
        result[name] = item
    return result


def warp(source, displacement):
    """Sample source(x+flow(x)), bilinear, zero padding, align_corners=True."""
    h, w = source.shape[-2:]
    if displacement.shape != (1, 2, h, w):
        raise ValueError("Flow must have shape 1x2xHxW")
    y, x = torch.meshgrid(torch.arange(h, device=source.device, dtype=source.dtype),
                          torch.arange(w, device=source.device, dtype=source.dtype), indexing="ij")
    sx, sy = x + displacement[0, 0], y + displacement[0, 1]
    grid = torch.stack((2 * sx / (w - 1) - 1, 2 * sy / (h - 1) - 1), -1)[None]
    valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    return F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=True), valid


def fb_mask(forward, backward, alpha=.01, beta=.5):
    forward_at_previous, bounds = warp(forward, backward)
    residual = (backward + forward_at_previous).square().sum(1)[0]
    magnitude = (backward.square() + forward_at_previous.square()).sum(1)[0]
    return bounds & (residual <= beta + alpha * magnitude)


def temporal_metrics(previous, current, gt_previous, gt_current, backward, valid, regions):
    prev_warp, bounds = warp(previous, backward)
    gt_warp, _ = warp(gt_previous, backward)
    valid = valid & bounds
    pred_delta, gt_delta = current - prev_warp, gt_current - gt_warp
    maps = {"twe_l1": pred_delta[0].abs().mean(0),
            "gt_warp_residual_l1": gt_delta[0].abs().mean(0),
            "residual_change_l1": (pred_delta - gt_delta)[0].abs().mean(0)}
    result = {}
    for name, region in regions.items():
        if region is None:
            result[name] = {"available": False, "reason": "missing_reliable_semantic_mask"}
            continue
        mask = valid & region
        region_n, n = int(region.sum()), int(mask.sum())
        result[name] = dict(available=n > 0, valid_pixels=n, region_pixels=region_n,
                            valid_fraction_of_frame=float(mask.float().mean()),
                            valid_fraction_of_region=n / region_n if region_n else None,
                            **{k: masked_mean(v, mask) for k, v in maps.items()})
    return result


def numerical_self_test():
    torch.set_num_threads(2)
    torch.manual_seed(5)
    a = torch.rand(1, 3, 32, 40)
    mask = torch.ones(32, 40, dtype=torch.bool)
    q = quality_metrics(a, a, {"full": mask})["full"]
    assert q["mse"] == 0 and q["psnr_is_infinite"] and abs(q["ssim"] - 1) < 1e-5
    c, d = torch.zeros_like(a), torch.full_like(a, .1)
    q = quality_metrics(c, d, {"full": mask})["full"]
    assert abs(q["psnr"] - 20) < 1e-4 and abs(q["mae"] - .1) < 1e-6
    forward = torch.zeros(1, 2, 32, 40)
    backward = forward.clone()
    forward[:, 0] = 1
    backward[:, 0] = -1
    valid = fb_mask(forward, backward)
    assert not valid[:, 0].any() and valid[:, 1:].all()
    moved, _ = warp(a, backward)
    t = temporal_metrics(a, moved, a, moved, backward, valid, {"full": mask})["full"]
    assert t["twe_l1"] < 1e-7 and t["gt_warp_residual_l1"] < 1e-7
    changed = moved + .05
    t = temporal_metrics(a, changed, a, moved, backward, valid, {"full": mask})["full"]
    assert abs(t["twe_l1"] - .05) < 1e-6 and abs(t["residual_change_l1"] - .05) < 1e-6
    bad_forward = forward + 10
    assert not fb_mask(bad_forward, backward).any()
    single = torch.zeros_like(mask); single[10, 10] = True
    assert int(dilate(single, 2).sum()) == 25
    print(json.dumps({"passed": True, "checks": ["identity_quality", "known_psnr", "warp_direction",
          "bounds_mask", "fb_occlusion_rejection", "valid_pixel_normalization", "gt_residual", "dilation"]}))


if __name__ == "__main__":
    numerical_self_test()
