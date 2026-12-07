"""Frozen official/exported checkpoints with the common 512x288 pixel protocol."""
import numpy as np
import torch
from PIL import Image
from .common import Path, sha, WEIGHTS, EXPECTED, WH
from .runtime import SingleStepHarmonizer


TRAINED = Path('/mnt/hlk/runs/harmonizer_storm_splatad_paper_512x288_20261202/train/model_3000.pkl')
TRAINED_SHA = '602630df64d5d7efae9357a1f41afea14d1fef5f360a3ecf86a6e693b5fe940c'


class SequenceHarmonizer(SingleStepHarmonizer):
    def __init__(self, checkpoint='official'):
        super().__init__()
        if checkpoint=='official':
            self.checkpoint_path,self.checkpoint_sha=WEIGHTS,EXPECTED[WEIGHTS]
        elif checkpoint=='trained3000':
            from harmonizer_training.backend import load_exported_weights
            assert sha(TRAINED)==TRAINED_SHA
            load_exported_weights(self.model,TRAINED)
            self.checkpoint_path,self.checkpoint_sha=TRAINED,TRAINED_SHA
        else:
            raise ValueError('Unknown registered checkpoint')
        self.model.eval().set_eval()
        assert not any(p.requires_grad for p in self.model.parameters())

    @torch.inference_mode()
    def predict_frame(self, current, history=(), timestep=250):
        assert len(history) in (0,4)
        assert all(p.mode=='RGB' and p.size==WH for p in [current,*history])
        torch.manual_seed(42)
        state=torch.cat([self.tensor(p) for p in [current,*history]],dim=2)
        self.calls.clear();self.dit_calls=0
        before=torch.cuda.get_rng_state()
        latent=self.model.vae_encode(state)
        encode_rng_changed=not torch.equal(before,torch.cuda.get_rng_state())
        sigma=torch.tensor([timestep],device=latent.device,dtype=latent.dtype)/1000
        denoised=self.model.unet.denoise(xt_B_C_T_H_W=latent,sigma=sigma,condition=self.model.condition).x0
        output=self.model.vae_decode(denoised)
        assert output.shape==state.shape and torch.isfinite(output).all()
        assert self.dit_calls==len(self.calls)==1 and torch.equal(self.calls[0][0],sigma)
        pixels=output[0,:,0].float().mul(.5).add(.5).clamp(0,1).mul(255).to(torch.uint8)
        return Image.fromarray(pixels.permute(1,2,0).cpu().numpy()),{
            'timestep':timestep,'sigma':float(sigma.float().item()),'sigma_dtype':str(sigma.dtype),
            'input_shape':list(state.shape),'latent_shape':list(latent.shape),'output_shape':list(output.shape),
            'history_frames':len(history),'history_order':'newest first; current at slot 0',
            'dit_calls':self.dit_calls,'denoise_calls':len(self.calls),
            'vae_encode_cuda_rng_changed':encode_rng_changed,'trainable_parameters':0}
