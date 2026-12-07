"""Inspect wrapper training flags without running any neural forward."""
import inspect
import json
import torch
from pix2pix_turbo_harmonizer import Pix2Pix_Turbo

model = Pix2Pix_Turbo(
    pretrained_path="/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl",
    timestep=250, train_full_unet=True, freeze_vae=False,
    vae_skip_connection=False, use_sched=True,
    device=torch.device("cuda:0"), dtype=torch.bfloat16)
model.set_eval()
model.eval().requires_grad_(False)
model.to(device="cuda:0", dtype=torch.bfloat16)
result = {"trainable": [n for n, p in model.named_parameters() if p.requires_grad], "training": []}
for name, module in model.named_modules():
    if module.training:
        result["training"].append({"name": name, "type": type(module).__module__ + "." + type(module).__name__,
            "train_source": inspect.getsource(type(module).train),
            "forward_source": inspect.getsource(type(module).forward)})
print(json.dumps(result, indent=2))
