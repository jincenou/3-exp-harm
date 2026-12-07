"""Inspect the actual loaded modules, not an unused repository implementation."""
import json
import sys
import inspect
import hashlib
from pathlib import Path
OLD=Path('/mnt/ojc/workplace2/dh_history_rollout/b_experiment')
sys.path.insert(0,str(OLD/'code'))
import torch
from b_model import build,save_json

RUN=Path(__file__).resolve().parents[1]
torch.cuda.set_device(0)
cfg=json.loads((OLD/'configs/full_compute_candidate.json').read_text())
model,audit=build(cfg,device='cuda:0')
inventory=[]
sources={}
for name,module in model.named_modules():
    if ('attn' in name.lower() or 'attention' in type(module).__name__.lower()) and (
        name.endswith(('self_attn','cross_attn','attn_op')) or 'Attention' in type(module).__name__):
        cls=type(module);qualified=cls.__module__+'.'+cls.__name__
        attributes={}
        for key in ['backend','deterministic','is_selfattn','qkv_format','attn_mask_type']:
            if hasattr(module,key):attributes[key]=str(getattr(module,key))
        inventory.append({'name':name,'class':qualified,'attributes':attributes})
        if qualified not in sources:
            try:
                path=inspect.getfile(cls)
                source=inspect.getsource(cls)
                with Path(path).open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            except (OSError,TypeError) as exc:
                path=source=str(exc);digest=None
            sources[qualified]={'path':path,'file_sha256':digest,'class_source':source}
result={'inventory':inventory,'classes':sources,'torch_version':torch.__version__,
        'torch_deterministic_algorithms_enabled':torch.are_deterministic_algorithms_enabled(),
        'unet_class':type(model.unet).__module__+'.'+type(model.unet).__name__}
save_json(RUN/'backend_inventory.json',result)
print(json.dumps({'unet_class':result['unet_class'],'module_count':len(inventory),'classes':{k:v['path'] for k,v in sources.items()},'sample_modules':inventory[:4]},indent=2),flush=True)
