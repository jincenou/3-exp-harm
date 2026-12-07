"""CPU-only checks of the new review's implementation/mathematical claims."""
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F

torch.set_num_threads(2)
torch.manual_seed(42)
root = Path('/mnt/ojc/workplace2/dh_moe_research')
source = Path('/mnt/ojc/workplace2/freq_check/repo/src/models/degradation_features.py')
spec = importlib.util.spec_from_file_location('reviewed_frequency', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
extractor = module.DegradationFeatureExtractor().eval()
x = torch.rand(4, 3, 64, 64)
x[1:2] = F.avg_pool2d(x[1:2], 3, stride=1, padding=1)
x[2:3] = F.avg_pool2d(x[2:3], 9, stride=1, padding=4)
x[3:4] = F.avg_pool2d(x[3:4], 15, stride=1, padding=7)
with torch.no_grad():
    individually = torch.cat(tuple(map(extractor, x.split(1))), dim=0)
    batched = extractor(x)
    expected = individually.roll(2, dims=0)
    assert torch.allclose(batched[:, :5], expected[:, :5], atol=1e-5, rtol=1e-5)
    assert torch.allclose(batched[:, 5:], individually[:, 5:], atol=1e-5, rtol=1e-5)
    mismatch = float((batched[:, :5] - individually[:, :5]).abs().max())
    assert mismatch > .01
    original_shift = torch.fft.fftshift
    # Temporary process-local probe; the author's source and weights stay untouched.
    with patch('torch.fft.fftshift', side_effect=lambda v: original_shift(v, dim=(-2, -1))):
        corrected = extractor(x)
    assert torch.allclose(corrected, individually, atol=1e-5, rtol=1e-5)

z = torch.randn(16, 8, dtype=torch.float64)
q1, q2 = F.layer_norm(z, (8,)), F.layer_norm(3*z+7, (8,))
norm_difference = float((q1-q2).abs().max())
assert norm_difference < 1e-3
base = torch.tensor([1., -.9], dtype=torch.float64).sum()
changed = (torch.tensor([1., -.9], dtype=torch.float64)*torch.tensor([1.5,.5])).sum()
assert abs(float(changed/base)-10.5) < 1e-6

u = torch.tensor([1., 2.], dtype=torch.float64)
u = u / u.norm()
p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
optimizer = torch.optim.AdamW([p], lr=.1, weight_decay=0.)
gradient = torch.tensor([2., -1.], dtype=torch.float64)
p.grad = gradient - u * torch.dot(u, gradient)
projected_overlap = float(torch.dot(u, p.grad).abs())
optimizer.step()
update_overlap = float(torch.dot(u, p.detach()).abs())
assert projected_overlap < 1e-12 and update_overlap > .01

result = dict(passed=True, scope='Synthetic CPU diagnostics, not model quality evaluation',
    torch_version=torch.__version__, frequency_source=str(source),
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    frequency_batch_order=[2,3,0,1], mismatched_frequency_dimensions=[0,1,2,3,4],
    batch_vs_single_max_error=mismatch,
    batch_vs_shifted_single_first5_max_error=float((batched[:,:5]-expected[:,:5]).abs().max()),
    last2_vs_single_max_error=float((batched[:,5:]-individually[:,5:]).abs().max()),
    spatial_only_shift_vs_single_max_error=float((corrected-individually).abs().max()),
    layernorm_affine_input_max_difference=norm_difference,
    fixed_coefficient_sum_residual_amplification=float(changed/base),
    projected_gradient_overlap=projected_overlap, adamw_update_overlap=update_overlap,
    author_source_modified=False, current_rank_uses_frequency=False)
(root/'audit/supplement_check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps(result,indent=2,allow_nan=False))
