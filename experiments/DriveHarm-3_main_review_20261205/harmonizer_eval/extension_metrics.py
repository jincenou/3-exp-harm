"""Frozen LPIPS-VGG v0.1 and author-converted Kinetics-400 I3D extensions."""
import hashlib
import sys
import numpy as np
import torch
from .common import ROOT, WORK, Path, sha

VGG = Path('/mnt/ojc/models/torch_cache/hub/checkpoints/vgg16-397923af.pth')
CALIBRATION = ROOT / 'models/metrics/lpips_v0.1_vgg.pth'
I3D = WORK / 'dh_scene/models/i3d_torchscript.pt'
EXT_WEIGHTS = {
    VGG: '397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0',
    CALIBRATION: 'a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868',
    I3D: 'bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2',
}


def verify_weights():
    for p, expected in EXT_WEIGHTS.items(): assert sha(p) == expected, p


def source_identity():
    names = ['harmonizer_eval/extension_metrics.py','harmonizer_eval/statistics.py',
             'vendor/lpips/__init__.py','vendor/lpips/lpips.py','vendor/lpips/pretrained_networks.py']
    return {n: sha(ROOT/n) for n in names}


def freeze_eval(module):
    module.eval()
    for parameter in module.parameters(): parameter.requires_grad_(False)
    assert not any(p.requires_grad for p in module.parameters())
    return module


class LPIPSVGG:
    def __init__(self, device='cuda'):
        self.device = torch.device(device)
        for p in (VGG, CALIBRATION): assert sha(p) == EXT_WEIGHTS[p], p
        cache = Path(torch.hub.get_dir()) / 'checkpoints' / VGG.name
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists(): cache.symlink_to(VGG)
        assert sha(cache) == EXT_WEIGHTS[VGG]
        vendor = str(ROOT / 'vendor')
        if vendor not in sys.path: sys.path.insert(0, vendor)
        import lpips
        assert Path(lpips.__file__).resolve() == ROOT/'vendor/lpips/__init__.py'
        self.model = freeze_eval(lpips.LPIPS(net='vgg', version='0.1', spatial=False,
            model_path=str(CALIBRATION), pnet_rand=False, pnet_tune=False,
            use_dropout=True, eval_mode=True, verbose=False).to(self.device))

    @torch.inference_mode()
    def __call__(self, a, b):
        assert a.shape == b.shape and a.ndim == 3 and a.shape[2] == 3
        assert a.dtype == b.dtype == np.uint8
        x = torch.from_numpy(a.copy()).permute(2,0,1).unsqueeze(0).to(self.device).float()/127.5-1
        y = torch.from_numpy(b.copy()).permute(2,0,1).unsqueeze(0).to(self.device).float()/127.5-1
        with torch.autocast(self.device.type, enabled=False): result = self.model(x,y)
        assert result.shape == (1,1,1,1) and torch.isfinite(result).all()
        return float(result.item())


class AuthorI3D:
    def __init__(self, device='cuda'):
        assert sha(I3D) == EXT_WEIGHTS[I3D]
        self.device = torch.device(device)
        self.model = freeze_eval(torch.jit.load(str(I3D), map_location=self.device))
        self.forward_code_sha256 = hashlib.sha256(self.model.code.encode()).hexdigest()

    @torch.inference_mode()
    def __call__(self, frames):
        assert frames.ndim == 4 and frames.shape[0] == 16 and frames.shape[-1] == 3 and frames.dtype == np.uint8
        x = torch.from_numpy(frames.copy()).permute(3,0,1,2).unsqueeze(0).contiguous().to(self.device,dtype=torch.float32)
        # Fix one execution path: default JIT first/repeated plans differed by
        # 2e-5 in the engineering witness. This changes no weights or equations.
        with torch.autocast(self.device.type, enabled=False), torch.jit.optimized_execution(False):
            features = self.model(x, rescale=True, resize=True, return_features=True)
        assert features.shape == (1,400) and features.dtype == torch.float32 and torch.isfinite(features).all()
        return features[0].cpu().numpy()
