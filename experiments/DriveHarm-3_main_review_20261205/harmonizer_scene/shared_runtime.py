"""Scene experts on the unchanged common 512x288 numerical inference path."""
import torch
from harmonizer_eval.sequence_runtime import SequenceHarmonizer
from vendor.existing_moe.adapter_autocast import scope_adapter_autocast
from .adapters import insert_adapters,load_adapter,set_route,common_state
from .runtime import specification,eligible
from .prepare import RUN,sha

class SharedScene(SequenceHarmonizer):
    def __init__(self,method,engineering=False):
        cfg,path=specification(method);self.method=method
        checkpoint=None
        if method!='A0':
            checkpoint=torch.load(RUN/'training/engineering_common/latest.pt',map_location='cpu',weights_only=False) if engineering else eligible(path)
        super().__init__('official')
        self.adapters={}
        if checkpoint:
            self.adapters=insert_adapters(self.model,cfg['rank'],cfg['lora_alpha'],42,(4,9,14,19),cfg['routing_mode'])
            state=common_state(checkpoint['adapter'],cfg['routing_mode'],cfg['rank'],8,cfg['lora_alpha'],42) if engineering else checkpoint['adapter']
            load_adapter(self.model,state);scope_adapter_autocast(self.adapters)
        if method in ('E0','E1'):set_route(self.model,int(method[-1]))
        self.model.eval().requires_grad_(False)

    def predict_frame(self,current,history=(),timestep=250):
        if history or timestep!=250:raise ValueError('Fixed single-frame tau250 inference required')
        image,event=super().predict_frame(current,(),250)
        event.update(adapter_method=self.method,adapter_autocast='BF16 scoped to adapter forwards',routing_granularity='one expert for the entire image and all four adapter layers')
        return image,event
