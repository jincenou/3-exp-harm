"""Small CPU behavior checks; no pretrained models, downloads, or parameter updates."""
import json
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import torch
from torch import nn

ROOT = Path('/mnt/ojc/workplace2/DriveHarm-3_main_review_20261205')
sys.path.insert(0, str(ROOT))
from harmonizer_training.data import Frame, assign_history, example
from harmonizer_training.infer import enhance_clip
from harmonizer_training.paper_loss import HarmonizerPaperLoss, flow_with_visibility
from harmonizer_training.recipe import load_recipe
from harmonizer_training.train import FramePredictions

torch.set_num_threads(2)
checks = {}


def record(name, **values):
    checks[name] = {'passed': True, **values}


# Identity layers isolate the loss arithmetic; this is not pretrained VGG parity.
criterion = HarmonizerPaperLoss(nn.Sequential(*(nn.Identity() for _ in range(30))))
zero = torch.zeros(1, 3, 128, 128)
zero_flow = torch.zeros(1, 2, 128, 128)
flow = flow_with_visibility(zero_flow, zero_flow)
loss, terms = criterion(zero, zero, previous_prediction=zero, flow=flow)
assert loss.item() == 0 and flow.visible.all()
record('identical_images_zero_loss', terms={k: v.item() for k, v in terms.items()})

pred = torch.ones_like(zero, requires_grad=True)
prev = torch.zeros_like(zero, requires_grad=True)
loss, terms = criterion(pred, zero, previous_prediction=prev, flow=flow)
assert terms['l2'].item() == 1.0 and terms['temporal'].item() == 3.0
loss.backward()
assert pred.grad.abs().sum() > 0 and prev.grad.abs().sum() > 0
record('temporal_rgb_sum_and_both_prediction_gradients',
       l2=terms['l2'].item(), temporal=terms['temporal'].item(),
       current_grad_abs_sum=pred.grad.abs().sum().item(),
       previous_grad_abs_sum=prev.grad.abs().sum().item())

backward = zero_flow.clone()
backward[:, 0] = 1
forward = -backward
translated = flow_with_visibility(backward, forward)
assert translated.visible[:, :, :, :-1].all() and not translated.visible[:, :, :, -1].any()
ramp = torch.arange(128).float().view(1, 1, 1, 128).expand(1, 3, 128, 128)
_, terms = criterion(ramp + 1, ramp + 1, previous_prediction=ramp, flow=translated)
assert terms['temporal'].item() < 1e-8
record('backward_flow_direction_and_boundary', visible_pixels=translated.visible.sum().item(),
       temporal=terms['temporal'].item())

huge = torch.full_like(zero_flow, 1000)
invisible = flow_with_visibility(huge, -huge)
_, terms = criterion(zero, zero, previous_prediction=torch.ones_like(zero), flow=invisible)
assert not invisible.visible.any() and terms['temporal'].item() == 0
record('empty_visible_mask_zero_temporal')


class CountingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.calls = []

    def forward(self, x):
        self.calls.append(tuple(x.shape))
        return x * self.scale


for recompute in (False, True):
    model = CountingModel()
    wrapped = FramePredictions(model, recompute)
    current, previous = wrapped(torch.ones(1, 3, 5, 16, 16), torch.ones(1, 3, 1, 16, 16))
    assert current.shape == previous.shape == (1, 3, 16, 16)
    assert len(model.calls) == 2
    (current.sum() + previous.sum()).backward()
    assert model.scale.grad > 0
    record(f'two_temporal_predictions_recompute_{recompute}',
           total_calls_including_backward=len(model.calls), output_shape=list(current.shape))

recipe = load_recipe()
track = [Frame(str(i), 'scene', 'CAM_FRONT', i * 100000, Path(f'{i}.png'), Path(f'gt{i}.png')) for i in range(7)]
assign_history(track, 450000, 4)
rows = [example(f, 'STORM', {}, 4) for f in track]
assert [len(row['inputs']) for row in rows] == [1, 1, 1, 1, 5, 5, 5]
assert len(rows[4]['previous_inputs']) == 1 and len(rows[5]['previous_inputs']) == 5
track[-1].time += 1000000
assign_history(track, 450000, 4)
assert track[-1].past == []
record('data_history_switch_and_gap_reset', input_window_lengths=[len(row['inputs']) for row in rows],
       first_temporal_previous_length=len(rows[4]['previous_inputs']))


class ClipProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.slots = []

    def forward(self, x):
        self.slots.append(x[0, 0, :, 0, 0].tolist())
        return torch.zeros_like(x)


with tempfile.TemporaryDirectory(prefix='driveharm_review_', dir='/tmp') as temp:
    temp = Path(temp)
    frames = []
    for i in range(6):
        p = temp / f'{i:03d}.png'
        Image.new('RGB', (20, 12), (20 * i, 20 * i, 20 * i)).save(p)
        frames.append(p)
    output = temp / 'output'
    output.mkdir()
    model = ClipProbe()
    enhance_clip(model, frames, output, recipe, torch.device('cpu'))
    assert [len(x) for x in model.slots] == [1, 1, 1, 1, 5, 5]
    assert all(model.slots[4][i] > model.slots[4][i+1] for i in range(4))
    with Image.open(output / '000.png') as image:
        assert image.size == (512, 288) and image.getpixel((0, 0)) == (128, 128, 128)
    record('inference_history_order_and_rounding', slot_lengths=[len(x) for x in model.slots],
           fifth_frame_slot_values=model.slots[4], zero_model_output_png_rgb=[128, 128, 128],
           truncation_reference_rgb=[127, 127, 127])

result = {
    'scope': 'CPU algebra, control flow and synthetic PNG checks only; not CUDA/VGG/RAFT/Cosmos parity',
    'repository': str(ROOT),
    'environment': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'Pillow': PIL.__version__},
    'weights_loaded': False,
    'optimizer_steps': 0,
    'recipe': asdict(recipe),
    'checks': checks,
}
dest = Path(__file__).with_suffix('.json')
dest.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'passed': len(checks), 'report': str(dest), 'scope': result['scope']}, indent=2))
