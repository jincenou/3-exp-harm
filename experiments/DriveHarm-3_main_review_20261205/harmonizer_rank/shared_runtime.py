"""Rank adapters on the unchanged common 512x288 inference implementation."""
import torch
from harmonizer_eval.sequence_runtime import SequenceHarmonizer
from harmonizer_eval.common import sha
from vendor.existing_moe.adapter_autocast import scope_adapter_autocast
from .adapters import insert_adapters, load_adapter
from .model import ROOT, CODE
import json


class SharedRank(SequenceHarmonizer):
    def __init__(self, mode, initial=False):
        if mode not in ('U','static','strength','rank'):
            raise ValueError('Unknown study method')
        self.method = mode
        routing = 'static' if mode=='U' else mode
        cfg = json.loads((CODE/f'configs/{routing}.json').read_text())
        path = cfg['initial_adapter'] if initial or mode=='U' else ROOT/f'training/{mode}/final.pt'
        if initial or mode=='U':
            if sha(path)!=cfg['initial_adapter_sha256']:
                raise ValueError('Uniform start identity changed')
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        if not initial and mode!='U':
            if not checkpoint['complete'] or checkpoint['step']!=3208 or checkpoint['identity']['engineering']:
                raise ValueError('Only the complete formal final checkpoint is eligible')
            if checkpoint['identity']['routing_mode']!=mode:
                raise ValueError('Checkpoint mode mismatch')
        super().__init__('official')
        self.adapters=insert_adapters(self.model,8,8,42,(4,9,14,19),routing)
        load_adapter(self.model,checkpoint['adapter'])
        scope_adapter_autocast(self.adapters)
        self.model.eval().requires_grad_(False)
        self.adapter_checkpoint=str(path)
        self.adapter_sha256=sha(path)

    def enable_adapters(self, enabled):
        for module in self.adapters.values():
            module.enabled=bool(enabled)

    def predict_frame(self,current,history=(),timestep=250):
        if history or timestep!=250:
            raise ValueError('Shared rank inference fixes h0 and t250')
        picture,event=super().predict_frame(current,(),250)
        event.update(adapter_method=self.method,adapter_autocast='BF16 scoped to adapter forwards',
                     adapter_master_parameters='FP32',router_compute='FP32',adapter_sha256=self.adapter_sha256)
        return picture,event
