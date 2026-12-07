"""Rank-r adapters and image-global expert routing at four actual FFN calls."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self, base, rank=8, alpha=8.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = int(rank), float(alpha)
        self.scale = self.alpha / self.rank
        self.enabled = True
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.register_buffer('bank_a', None, persistent=False)
        self.register_buffer('bank_b', None, persistent=False)
        self.active_index = 0
        self.active_weights = None

    def forward(self, h):
        y = self.base(h)
        if not self.enabled:
            return y
        if self.bank_a is None:
            return y + F.linear(F.linear(h, self.a), self.b) * self.scale
        if self.active_weights is None:
            a, b = self.bank_a[self.active_index], self.bank_b[self.active_index]
            return y + F.linear(F.linear(h, a), b) * self.scale
        # Concatenating low-rank factors computes sum_k p_k B_k A_k without cross terms.
        a = self.bank_a.flatten(0, 1)
        b = (self.bank_b * self.active_weights[:, None, None]).permute(1, 0, 2).flatten(1, 2)
        return y + F.linear(F.linear(h, a), b) * self.scale


def insert_adapters(model, rank=8, alpha=8.0, seed=42, layers=(4, 9, 14, 19)):
    if len(model.unet.dit.blocks) != 20:
        raise ValueError('Unexpected DiT depth')
    modules = {}
    for i in layers:
        mlp = model.unet.dit.blocks[i].mlp
        if not isinstance(mlp.layer2, nn.Linear) or tuple(mlp.layer2.weight.shape) != (1280, 5120):
            raise ValueError(f'Unexpected FFN projection at {i}')
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed + i)
            mlp.layer2 = LowRank(mlp.layer2, rank, alpha)
        modules[f'unet.dit.blocks.{i}.mlp.layer2'] = mlp.layer2
    return modules


def adapter_state(model):
    return {name + '.' + key: getattr(module, key).detach().cpu().clone()
            for name, module in model.named_modules() if isinstance(module, LowRank)
            for key in ('a', 'b')}


def load_adapter(model, state):
    expected = adapter_state(model)
    if set(expected) != set(state):
        raise ValueError(f'Adapter names mismatch: {set(expected) ^ set(state)}')
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            if tuple(params[name].shape) != tuple(value.shape):
                raise ValueError(f'Adapter shape mismatch: {name}')
            if not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite adapter: {name}')
            params[name].copy_(value)


def expand_state(state, new_rank, old_alpha, new_alpha, seed=42):
    """Return an exactly equivalent higher-rank state before BF16 roundoff."""
    result = {}
    prefixes = sorted(name[:-2] for name in state if name.endswith('.a'))
    for i, prefix in enumerate(prefixes):
        old_a, old_b = state[prefix + '.a'], state[prefix + '.b']
        old_rank = old_a.shape[0]
        if new_rank < old_rank:
            raise ValueError('Expansion cannot decrease rank')
        generator = torch.Generator(device='cpu').manual_seed(seed + i)
        a = torch.empty(new_rank, old_a.shape[1], dtype=old_a.dtype)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        b = torch.zeros(old_b.shape[0], new_rank, dtype=old_b.dtype)
        a[:old_rank] = old_a
        b[:, :old_rank] = old_b * ((old_alpha / old_rank) / (new_alpha / new_rank))
        result[prefix + '.a'], result[prefix + '.b'] = a, b
    return result


def load_bank(model, states):
    if not states:
        raise ValueError('Empty expert bank')
    expected = adapter_state(model)
    if any(set(s) != set(expected) for s in states):
        raise ValueError('Expert bank names differ')
    for name, module in model.named_modules():
        if isinstance(module, LowRank):
            module.bank_a = torch.stack([s[name + '.a'] for s in states]).to(module.a)
            module.bank_b = torch.stack([s[name + '.b'] for s in states]).to(module.b)
            if module.bank_a.shape[1:] != module.a.shape or module.bank_b.shape[1:] != module.b.shape:
                raise ValueError('Expert bank rank/shape differs')
            if not torch.isfinite(module.bank_a).all() or not torch.isfinite(module.bank_b).all():
                raise ValueError('Nonfinite expert bank')
            module.active_index, module.active_weights = 0, None


def set_route(model, index=None, weights=None):
    """Set one image-global choice shared by every inserted layer."""
    if (index is None) == (weights is None):
        raise ValueError('Provide exactly one of index or weights')
    for module in model.modules():
        if isinstance(module, LowRank):
            if module.bank_a is None:
                raise RuntimeError('Load an expert bank before selecting it')
            k = module.bank_a.shape[0]
            if index is not None:
                if not 0 <= int(index) < k:
                    raise ValueError('Expert index outside bank')
                module.active_index, module.active_weights = int(index), None
            else:
                w = torch.as_tensor(weights, dtype=torch.float32, device=module.a.device)
                if w.shape != (k,) or not torch.isfinite(w).all() or (w < 0).any() or abs(w.sum().item() - 1) > 1e-6:
                    raise ValueError('Mixture weights must be finite, nonnegative, sum to one')
                module.active_weights = w


def enable_adapters(model, enabled=True):
    for module in model.modules():
        if isinstance(module, LowRank):
            module.enabled = bool(enabled)
