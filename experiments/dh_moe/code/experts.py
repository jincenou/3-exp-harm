"""Dense, locally gated rank-4 residuals with matched initialization."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class DualExpert(nn.Module):
    def __init__(self, base, mode, rank=4):
        super().__init__()
        self.base=base
        self.mode=mode
        self.enabled=True
        self.mean_gate=False
        self.collect=False
        self.stats=None
        self.gate_map=None
        self.rank=rank
        self.scale=1.0  # alpha=rank=4
        d_in,d_out=base.in_features,base.out_features
        # FP32 master parameters, BF16 matrix multiplies through autocast.
        self.a1=nn.Parameter(torch.empty(rank,d_in,device=base.weight.device))
        self.a2=nn.Parameter(torch.empty(rank,d_in,device=base.weight.device))
        self.b1=nn.Parameter(torch.zeros(d_out,rank,device=base.weight.device))
        self.b2=nn.Parameter(torch.zeros(d_out,rank,device=base.weight.device))
        nn.init.kaiming_uniform_(self.a1,a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.a2,a=math.sqrt(5))
        if mode in ('B2','B3'):
            self.router=nn.Linear(d_in,2,device=base.weight.device,dtype=torch.float32)
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)
        self.base.requires_grad_(False)

    def forward(self,h):
        y=self.base(h)
        if not self.enabled:return y
        e1=F.linear(F.linear(h,self.a1),self.b1)*self.scale
        e2=F.linear(F.linear(h,self.a2),self.b2)*self.scale
        if self.mode=='B1':
            g1=g2=0.5
        else:
            g=torch.sigmoid(self.router(h))
            if self.mode=='B2' or self.mean_gate:g=g.mean(dim=-1,keepdim=True).expand_as(g)
            g1,g2=g[...,0:1],g[...,1:2]
            if self.collect:
                self.gate_map=g.detach().float().mean(dim=(0,1)).cpu()
                self.stats=dict(gate_mean=g.detach().float().mean(dim=tuple(range(g.ndim-1))).cpu().tolist(),
                    gate_std=g.detach().float().flatten(0,-2).std(dim=0).cpu().tolist(),
                    gate_difference=float((g1-g2).abs().mean()),e1_rms=float(e1.float().square().mean().sqrt()),
                    e2_rms=float(e2.float().square().mean().sqrt()),
                    gate1_histogram=torch.histc(g1.detach().float(),bins=10,min=0,max=1).cpu().int().tolist(),
                    gate2_histogram=torch.histc(g2.detach().float(),bins=10,min=0,max=1).cpu().int().tolist())
        return y+g1*e1+g2*e2

def insert_experts(model,mode):
    assert mode in ('B1','B2','B3')
    assert len(model.unet.dit.blocks)==20
    result={}
    for i in (4,9,14,19):
        # Fixed per-layer seed: B1's lack of router cannot shift the next expert.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(42+i)
            mlp=model.unet.dit.blocks[i].mlp
            assert isinstance(mlp.layer2,nn.Linear) and mlp.layer2.weight.shape==(1280,5120)
            mlp.layer2=DualExpert(mlp.layer2,mode)
            result[f'blocks.{i}.mlp.layer2']=mlp.layer2
    return result

def adapter_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}

def load_adapter(model,state):
    params=dict(model.named_parameters())
    assert set(state)=={n for n,p in params.items() if p.requires_grad}
    with torch.no_grad():
        for n,value in state.items():params[n].copy_(value)
