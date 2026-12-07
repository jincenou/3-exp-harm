import hashlib
import json
from pathlib import Path
import torch
from pix2pix_turbo_harmonizer import Pix2Pix_Turbo
from experts import insert_experts

ROOT=Path('/mnt/ojc/workplace2/dh_moe')

def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)

def build(mode):
    torch.manual_seed(42)
    model=Pix2Pix_Turbo(pretrained_path='/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl',
                       timestep=250,use_sched=True,freeze_vae=True,batch_size=1,dtype=torch.bfloat16)
    model.set_eval()
    experts={} if mode=='B0' else insert_experts(model,mode)
    allowed={id(p) for e in experts.values() for n,p in e.named_parameters() if not n.startswith('base.')}
    assert {id(p) for p in model.parameters() if p.requires_grad}==allowed
    return model,experts

def frozen_hash(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        if not p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
