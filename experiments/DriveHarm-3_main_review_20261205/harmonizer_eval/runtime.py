"""One clean-latent BF16 denoising call per timestep; no history or training."""
import sys
import time
import numpy as np
import torch
from PIL import Image

from .common import ROOT, WEIGHTS, COSMOS, GRID, WH


class SingleStepHarmonizer:
    def __init__(self):
        sys.path.insert(0, str(ROOT/'src'))
        import pix2pix_turbo_harmonizer as source
        from harmonizer_training.backend import load_initial_weights
        original_config = source.get_pipeline_config

        def config(*args, **kwargs):
            result = original_config(*args, **kwargs)
            result.net.atten_backend = 'torch'
            return result

        source.get_pipeline_config = config
        try:
            self.model = source.Pix2Pix_Turbo(
                timestep=250, use_sched=True, train_full_unet=True,
                freeze_vae=True, freeze_vae_encoder=True, vae_skip_connection=False,
                cosmos_checkpoint_dir=COSMOS, device='cuda', dtype=torch.bfloat16)
        finally:
            source.get_pipeline_config = original_config
        load_initial_weights(self.model, WEIGHTS)
        self.model.to(device='cuda', dtype=torch.bfloat16).eval()
        self.model.set_eval()
        assert not any(p.requires_grad for p in self.model.parameters())
        self.calls = []
        self.dit_calls = 0
        original = self.model.unet.denoise

        def counted(*args, **kwargs):
            self.calls.append((kwargs['sigma'].detach().clone(), tuple(kwargs['xt_B_C_T_H_W'].shape)))
            return original(*args, **kwargs)

        self.model.unet.denoise = counted
        self.hook = self.model.unet.dit.register_forward_hook(self._count)

    def _count(self, *args):
        self.dit_calls += 1

    def tensor(self, picture):
        assert picture.size == WH and picture.mode == 'RGB'
        return (torch.from_numpy(np.asarray(picture).copy()).permute(2,0,1).float()
                .div(127.5).sub(1)[None,:,None].to('cuda', dtype=torch.bfloat16))

    @torch.inference_mode()
    def encode(self, picture):
        return self.model.vae_encode(self.tensor(picture))

    @torch.inference_mode()
    def restore(self, latent, timestep):
        self.calls.clear()
        self.dit_calls = 0
        sigma = torch.tensor([timestep], device=latent.device, dtype=latent.dtype) / 1000
        denoised = self.model.unet.denoise(
            xt_B_C_T_H_W=latent, sigma=sigma, condition=self.model.condition).x0
        output = self.model.vae_decode(denoised)
        assert output.shape == (1,3,1,288,512) and torch.isfinite(output).all()
        assert len(self.calls) == self.dit_calls == 1
        assert torch.equal(self.calls[0][0], sigma) and self.calls[0][1][2] == 1
        pixels = output[0,:,0].float().mul(0.5).add(0.5).clamp(0,1).mul(255).to(torch.uint8)
        return Image.fromarray(pixels.permute(1,2,0).cpu().numpy()), {
            'timestep':timestep, 'sigma':sigma.float().item(), 'sigma_dtype':str(sigma.dtype),
            'latent_shape':list(latent.shape), 'dit_calls':self.dit_calls, 'denoise_calls':len(self.calls)}

    @torch.inference_mode()
    def predict(self, picture):
        torch.manual_seed(42)
        latent = self.encode(picture)
        pictures, events = [], []
        for t in GRID:
            p, event = self.restore(latent, t)
            pictures.append(p)
            events.append(event)
        return pictures, events


def probe():
    from .common import RUN, WORK, lines, image, save_json
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    started = time.monotonic()
    runner = SingleStepHarmonizer()
    row = lines(WORK/'dh_quality_shift/manifests/A_all.jsonl')[0]['versions']['production']
    src = image(row['input'], row['input_sha256'])
    pictures, events = runner.predict(src)
    for t,p in zip(GRID,pictures):
        p.save(RUN/'visuals'/f'preflight_t{t}.png')
    save_json(RUN/'audit/inference_probe.json', {'events':events,'seconds':time.monotonic()-started,
               'frozen_parameters':True,'shape':[512,288], 'source':row['input']})
    print('INFERENCE_PROBE_COMPLETE',time.monotonic()-started,flush=True)


if __name__ == '__main__':
    probe()
