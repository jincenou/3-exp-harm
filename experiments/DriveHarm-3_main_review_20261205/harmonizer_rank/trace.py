"""Observe the denoiser actually used, including during gradient-enabled training."""
import torch


class SingleStepTrace:
    def __init__(self, model):
        self.model = model
        self.events = []
        self.dit_calls = 0
        self.original = model.unet.denoise
        self.handle = model.unet.dit.register_forward_hook(self._count)
        model.unet.denoise = self._denoise

    def _count(self, *unused):
        self.dit_calls += 1

    def _denoise(self, *args, **kwargs):
        sigma = kwargs['sigma']
        expected = torch.tensor([250], device=sigma.device, dtype=sigma.dtype) / 1000
        if not torch.equal(sigma, expected):
            raise RuntimeError('Actual denoising sigma differs from frozen tau=250')
        shape = list(kwargs['xt_B_C_T_H_W'].shape)
        if len(shape) != 5 or shape[0] != 1 or shape[2] != 1:
            raise RuntimeError('Expected one image without history')
        self.events.append({'sigma': float(sigma.float().item()), 'sigma_dtype': str(sigma.dtype),
                            'latent_shape': shape, 'grad_enabled': torch.is_grad_enabled()})
        return self.original(*args, **kwargs)

    def reset(self):
        self.events.clear()
        self.dit_calls = 0

    def result(self):
        if len(self.events) != 1 or self.dit_calls != 1:
            raise RuntimeError('Prediction must contain one denoiser and one DiT call')
        return dict(self.events[0], denoise_calls=1, dit_calls=1, timestep=250, history_frames=0)

    def close(self):
        self.handle.remove()
        self.model.unet.denoise = self.original
