"""Whole-image environment experts; one selected factorization at every layer."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .vendor.uniform_adapters import expand_state


class Factors(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))


class LowRank(nn.Module):
    def __init__(self, base, rank=8, alpha=8., mode='static'):
        super().__init__()
        if mode not in ('static', 'bank'):
            raise ValueError('Only uniform or whole-image bank supported')
        self.base = base.requires_grad_(False)
        self.rank, self.scale, self.mode = rank, alpha / rank, mode
        self.enabled, self.active_index, self.active_weights = True, 0, None
        if mode == 'static':
            f = Factors(base, rank)
            self.a, self.b = f.a, f.b
        else:
            self.experts = nn.ModuleList([Factors(base, rank), Factors(base, rank)])

    def forward(self, h):
        y = self.base(h)
        if not self.enabled:
            return y
        if self.mode == 'static':
            return y + F.linear(F.linear(h, self.a), self.b) * self.scale
        if self.active_weights is None:
            f = self.experts[self.active_index]
            return y + F.linear(F.linear(h, f.a), f.b) * self.scale
        # Fixed mixtures are diagnostic only. Hard routing executes one expert.
        delta = sum(w * F.linear(F.linear(h, f.a), f.b)
                    for w, f in zip(self.active_weights, self.experts))
        return y + delta * self.scale


def insert_adapters(model, rank=8, alpha=8., seed=42, layers=(4,9,14,19), mode='static'):
    if len(model.unet.dit.blocks) != 20:
        raise ValueError('Unexpected DiT depth')
    modules = {}
    for index in layers:
        mlp = model.unet.dit.blocks[index].mlp
        if not isinstance(mlp.layer2, nn.Linear) or tuple(mlp.layer2.weight.shape) != (1280,5120):
            raise ValueError('Unexpected adapter location')
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed + index)
            mlp.layer2 = LowRank(mlp.layer2, rank, alpha, mode)
        modules[f'unet.dit.blocks.{index}.mlp.layer2'] = mlp.layer2
    return modules


def adapter_state(model):
    return {name + '.' + key: p.detach().cpu().clone()
            for name,m in model.named_modules() if isinstance(m,LowRank)
            for key,p in m.named_parameters() if not key.startswith('base.')}


def load_adapter(model,state):
    params = dict(model.named_parameters())
    if set(adapter_state(model)) != set(state):
        raise ValueError('Adapter key mismatch')
    with torch.no_grad():
        for key,value in state.items():
            if params[key].shape != value.shape or not torch.isfinite(value).all():
                raise ValueError('Invalid adapter tensor: '+key)
            params[key].copy_(value)


def common_state(state,mode,rank,old_alpha,new_alpha,seed):
    if mode == 'bank':
        result = {}
        for key,value in state.items():
            prefix,factor = key.rsplit('.',1)
            for expert in (0,1):
                result[f'{prefix}.experts.{expert}.{factor}'] = value.clone()
        return result
    old_rank = next(v.shape[0] for k,v in state.items() if k.endswith('.a'))
    return state if rank == old_rank else expand_state(state,rank,old_alpha,new_alpha,seed)


def set_route(model,index=None,weights=None):
    if (index is None) == (weights is None):
        raise ValueError('Exactly one route specification required')
    if index is not None and index not in (0,1):
        raise ValueError('Only two scene experts')
    if weights is not None and (len(weights)!=2 or min(weights)<0 or abs(sum(weights)-1)>1e-6):
        raise ValueError('Invalid global weights')
    count = 0
    for m in model.modules():
        if isinstance(m,LowRank) and m.mode == 'bank':
            m.active_index, m.active_weights = index, weights
            count += 1
    if count != 4:
        raise ValueError('Route must reach all four adapter layers')
