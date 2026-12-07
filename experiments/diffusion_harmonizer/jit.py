"""Load the exported single-frame network with its NVIDIA RMSNorm CUDA operator."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from PIL import Image
import torch
from torchvision.transforms import functional as F
import transformer_engine.pytorch  # Loads the image's native Transformer Engine extension.
import transformer_engine_torch as tex
from transformer_engine.pytorch.constants import TE_DType

root = Path(__file__).resolve().parent
weight = next(w for w in json.loads((root/"logs/weights.json").read_text()) if w["file"] == "harmonizer_nontemporal.pt")
weights_path = Path(weight["path"])
with weights_path.open("rb") as stream:
    if not weight["verified"] or hashlib.file_digest(stream, "sha256").hexdigest() != weight["sha256"]:
        raise ValueError(f"Unverified TorchScript file: {weights_path}")

# Register the v1.13 TorchScript signature in this process. The original NVIDIA
# inference wrapper returns the first output from the native rmsnorm_fwd kernel.
op = torch.library.Library("tex_ts", "FRAGMENT")
op.define("rmsnorm_fwd_inf_ts(Tensor input, Tensor weight, float eps, int sm_margin, bool zero_centered_gamma) -> Tensor")
calls = 0

@torch.library.impl(op, "rmsnorm_fwd_inf_ts", "CUDA")
def rmsnorm_forward(x, weight, eps, sm_margin, zero_centered_gamma):
    global calls
    calls += 1
    return tex.rmsnorm_fwd(x, weight, eps, None, None, TE_DType[x.dtype], sm_margin, zero_centered_gamma)[0]

run = Path(tempfile.mkdtemp(prefix="torchscript_", dir=root/"outputs"))
source = root/"official/examples/0.png"
model = torch.jit.load(str(weights_path)).eval()
print("Loaded:", model.forward.schema, flush=True)
with Image.open(source) as im:
    rgb = im.convert("RGB").resize((1024, 576), Image.Resampling.BILINEAR)
x = F.normalize(F.to_tensor(rgb), [0.5], [0.5])[None, :, None].to(device="cuda:0", dtype=torch.bfloat16)
with torch.inference_mode():
    y = model(x)
    torch.cuda.synchronize()
if not y.is_cuda or y.shape != x.shape or not torch.isfinite(y).all().item() or calls < 1:
    raise RuntimeError("Invalid TorchScript forward or RMSNorm was not executed on CUDA")
output = run/"0.png"
F.to_pil_image((y[0,:,0].float().cpu() * 0.5 + 0.5).clamp(0,1)).save(output)
with Image.open(output) as im:
    im.load()
    if im.size != (1024,576) or im.mode != "RGB":
        raise ValueError("Invalid TorchScript output")
result = dict(status="passed", loaded=True, forward_verified=True, schema=str(model.forward.schema),
              python=sys.executable, input=str(source), input_shape=list(x.shape), output_shape=list(y.shape),
              dtype=str(y.dtype), output=str(output), device=str(y.device), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
              cuda_rmsnorm_calls=calls, operator="tex_ts::rmsnorm_fwd_inf_ts",
              binding="Process-local TorchScript signature bound to NVIDIA transformer_engine_torch.rmsnorm_fwd",
              reference="NVIDIA/TransformerEngine@e5edd6cc3d5a868bb3fe4e81088d22aab505a30d",
              prebinding_error="Unknown builtin op: tex_ts::rmsnorm_fwd_inf_ts")
(run/"result.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
