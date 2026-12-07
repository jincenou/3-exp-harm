"""Frozen original Harmonizer, exact local B0 preprocessing and metrics."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchmetrics.functional.image import structural_similarity_index_measure
from pix2pix_turbo_harmonizer import Pix2Pix_Turbo

ROOT = Path('/mnt/ojc/workplace2/dh_tau')
WEIGHTS = Path('/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl')
GRID = [50, 100, 175, 250, 350, 500, 750]

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)

def build(tau=250):
    torch.manual_seed(42)
    model = Pix2Pix_Turbo(pretrained_path=str(WEIGHTS), timestep=int(tau),
                         use_sched=True, freeze_vae=True, batch_size=1, dtype=torch.bfloat16)
    model.set_eval()
    assert not any(p.requires_grad for p in model.parameters())
    return model

def set_tau(model, tau):
    assert int(tau) in GRID
    model.timesteps.fill_(int(tau))
    model.timesteps_int = int(tau)

def load_image(path):
    with Image.open(path) as im:
        im = im.convert('RGB').resize((1024, 576), Image.Resampling.LANCZOS)
        return torch.from_numpy(np.asarray(im, dtype=np.float32).copy()).permute(2,0,1)/127.5-1

def save_image(tensor, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    rgb = ((tensor.detach().float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).cpu().numpy()
    tmp = path.with_suffix('.tmp.png')
    Image.fromarray(rgb).save(tmp)
    tmp.replace(path)

def metrics(pred, gt, perceptual):
    a = pred.float().clamp(-1,1); b = gt.float()
    mse = ((a-b)/2).square().mean()
    return dict(lpips=float(perceptual(a,b).mean()),
                psnr=float(-10*torch.log10(mse.clamp_min(1e-12))),
                ssim=float(structural_similarity_index_measure((a+1)/2,(b+1)/2,data_range=1.)))

def roi_metrics(pred, gt, perceptual, bbox):
    if bbox is None:
        return dict(asset_lpips=None,asset_psnr=None,asset_ssim=None,roi=None)
    x0,y0,x1,y1 = np.array(bbox)*.64
    cx,cy = (x0+x1)/2,(y0+y1)/2
    w,h = max(x1-x0+32,64),max(y1-y0+32,64)
    x0=max(0,min(1024-int(np.ceil(w)),int(cx-w/2)));x1=min(1024,x0+int(np.ceil(w)))
    y0=max(0,min(576-int(np.ceil(h)),int(cy-h/2)));y1=min(576,y0+int(np.ceil(h)))
    region=metrics(pred[...,y0:y1,x0:x1],gt[...,y0:y1,x0:x1],perceptual)
    return {**{'asset_'+k:v for k,v in region.items()}, 'roi':[x0,y0,x1,y1]}

def single_identity(split, tau):
    return dict(protocol_sha256=sha(ROOT/'audit/protocol.json'), manifest_sha256=sha(ROOT/'audit'/f'{split}.jsonl'),
                core_sha256=sha(__file__), scan_sha256=sha(ROOT/'code/scan.py'), tau=int(tau), protocol='single_history0')

def validate_source(row):
    for field in ('input','gt'):
        assert sha(row['paths'][field]) == row['files'][field]['sha256'], (row['exposure_id'],field)
