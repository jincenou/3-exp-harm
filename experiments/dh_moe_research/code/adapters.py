"""Spatial low-rank component routing for the actual Harmonizer FFN.

Independent mechanism adaptation, not a reproduction of MoR-DASR. The base
projection is frozen. Static/strength/group/rank variants share the same rank-8
factorization and can start exactly from an existing uniform LoRA checkpoint.
No image-level expert dispatch, timestep changes, or auxiliary loss is added.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self, base, rank=8, alpha=8., mode='shared_rank'):
        super().__init__()
        if mode not in ('static', 'strength', 'group', 'rank', 'shared_rank'):
            raise ValueError('Unknown routing mode')
        if rank != 8:
            raise ValueError('This controlled adaptation fixes total rank to eight')
        self.base = base.requires_grad_(False)
        self.rank, self.alpha, self.scale = rank, float(alpha), float(alpha) / rank
        self.mode, self.enabled = mode, True
        self.intervention = 'normal'
        self.shared_rank = 4 if mode == 'shared_rank' else 0
        self.groups = {'static': 0, 'strength': 0, 'group': 2, 'rank': 8, 'shared_rank': 4}[mode]
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.strength = nn.Linear(rank, 1, device=base.weight.device, dtype=torch.float32) if mode != 'static' else None
        self.router = nn.Linear(rank, self.groups, device=base.weight.device, dtype=torch.float32) if self.groups else None
        self.reset_gates()
        self.capture = False
        self.last = None

    def reset_gates(self):
        for head in (self.strength, self.router):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def coefficients(self, z):
        # Normalize within the eight latent components, never across samples.
        # FP32 router computation avoids reducing tiny initial logit differences.
        with torch.autocast(z.device.type, enabled=False):
            features = F.layer_norm(z.float(), (self.rank,))
            strength = 2 * torch.sigmoid(self.strength(features))
            if self.router is None:
                relative = torch.ones_like(features)
                probabilities = None
            else:
                probabilities = self.router(features).softmax(-1)
                if self.intervention == 'uniform':
                    probabilities = torch.ones_like(probabilities) / self.groups
                elif self.intervention == 'global':
                    if probabilities.ndim != 5:
                        raise ValueError('Global intervention expects B,T,H,W,C')
                    probabilities = probabilities.mean((1, 2, 3), keepdim=True).expand_as(probabilities)
                elif self.intervention == 'shift':
                    if probabilities.ndim != 5:
                        raise ValueError('Spatial intervention expects B,T,H,W,C')
                    probabilities = probabilities.roll(shifts=probabilities.shape[3] // 2, dims=3)
                elif self.intervention != 'normal':
                    raise ValueError('Unknown intervention')
                routed = (self.groups * probabilities).repeat_interleave(
                    (self.rank - self.shared_rank) // self.groups, dim=-1)
                relative = torch.cat((torch.ones_like(features[..., :self.shared_rank]), routed), -1)
            if self.capture:
                self.last = {'strength': strength.detach(), 'relative': relative.detach(),
                             'probabilities': None if probabilities is None else probabilities.detach()}
            return strength * relative

    def forward(self, h):
        y = self.base(h)
        if not self.enabled:
            return y
        z = F.linear(h, self.a)
        if self.mode != 'static':
            z = (z.float() * self.coefficients(z)).to(z.dtype)
        return y + F.linear(z, self.b) * self.scale


def insert_adapters(model, rank=8, alpha=8., seed=42, layers=(4, 9, 14, 19), mode='shared_rank'):
    if len(model.unet.dit.blocks) != 20:
        raise ValueError('Unexpected DiT depth')
    modules = {}
    for index in layers:
        mlp = model.unet.dit.blocks[index].mlp
        if not isinstance(mlp.layer2, nn.Linear) or tuple(mlp.layer2.weight.shape) != (1280, 5120):
            raise ValueError('Unexpected actual FFN projection')
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed + index)
            mlp.layer2 = LowRank(mlp.layer2, rank, alpha, mode)
        modules[f'unet.dit.blocks.{index}.mlp.layer2'] = mlp.layer2
    return modules


def adapter_state(model):
    return {name + '.' + key: p.detach().cpu().clone()
            for name, module in model.named_modules() if isinstance(module, LowRank)
            for key, p in module.named_parameters() if not key.startswith('base.')}


def load_adapter(model, state):
    expected = adapter_state(model)
    legacy = {k for k in expected if k.endswith(('.a', '.b'))}
    if set(state) != set(expected) and set(state) != legacy:
        raise ValueError('Checkpoint adapter keys do not match this architecture')
    if set(state) == legacy:
        for module in model.modules():
            if isinstance(module, LowRank):
                module.reset_gates()
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            if value.shape != params[name].shape or not torch.isfinite(value).all():
                raise ValueError('Invalid adapter tensor: ' + name)
            params[name].copy_(value)


def expand_state(*args, **kwargs):
    raise ValueError('Rank expansion is outside this fixed-capacity comparison')


def enable_adapters(model, enabled=True):
    for module in model.modules():
        if isinstance(module, LowRank):
            module.enabled = bool(enabled)
