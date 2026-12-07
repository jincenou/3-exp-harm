"""Shared full-parameter Harmonizer training and deployment-matched RGB history."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

ROOT=Path(__file__).resolve().parents[1]
OFFICIAL=ROOT.parent.parent/'diffusion_harmonizer/official/src'
sys.path.insert(0,str(OFFICIAL))
from pix2pix_turbo_harmonizer import Pix2Pix_Turbo
from vae_memory import vae_call

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def load_rows(path):
    with Path(path).open() as f:return [json.loads(l) for l in f if l.strip()]

def rgb_tensor(path,size=(1024,576)):
    with Image.open(path) as im:
        rgb=im.convert('RGB').resize(size,Image.Resampling.BILINEAR)
    return transforms.Normalize([.5],[.5])(transforms.ToTensor()(rgb))

def history_roundtrip(prediction,original_size=(1600,900),size=(1024,576)):
    # Match frozen A: output conversion happens before resizing to native size.
    current=(prediction.detach().cpu()*.5+.5).clamp(0,1)
    image=transforms.ToPILImage()(current).resize(original_size,Image.Resampling.BICUBIC)
    image=image.resize(size,Image.Resampling.BILINEAR)
    return transforms.Normalize([.5],[.5])(transforms.ToTensor()(image))

class TrainableHarmonizer(Pix2Pix_Turbo):
    def vae_encode(self,state):
        return vae_call(self.vae.encode,self._inner_vae(),state)*self.sigma_data

    def vae_decode(self,latent):
        if self.vae_skip_connection:raise ValueError('Skip-connection architecture changes are excluded')
        if getattr(self,'decode_current_only',False) and latent.shape[2]>1:
            # Causal decoding: pixel frame zero depends only on latent zero.
            # Keep VIDEO normalization from the full T>1 call; calling the
            # tokenizer interface with a slice would incorrectly use IMG stats.
            z=latent[:,:,:1]/self.sigma_data
            vae=self.vae.model
            z=z*vae.video_std[:,:,:1].type_as(z)+vae.video_mean[:,:,:1].type_as(z)
            return vae_call(vae.decode,self._inner_vae(),z)
        return vae_call(self.vae.decode,self._inner_vae(),latent/self.sigma_data)

def build(cfg,initial=None,device='cuda:0'):
    torch.manual_seed(cfg['seed'])
    foundation=Path(cfg['foundation_directory'])
    for relative,digest in cfg['foundation_sha256'].items():
        if sha(foundation/relative)!=digest:raise ValueError(f'Foundation hash changed: {relative}')
    # Pin paths without modifying shared upstream or installed libraries.
    import pix2pix_turbo_harmonizer as upstream
    original_config=upstream.get_pipeline_config
    def pinned_config(*args,**kwargs):
        config=original_config(*args,**kwargs)
        config.dit_path=str(foundation/'model.pt')
        config.tokenizer['vae_pth']=str(foundation/'tokenizer/tokenizer.pth')
        return config
    upstream.get_pipeline_config=pinned_config
    original_load=torch.nn.Module.load_state_dict
    load_audit=[]
    def checked_load(module,state,*args,**kwargs):
        result=original_load(module,state,*args,**kwargs)
        names=set(dict(module.named_parameters()))
        missing=sorted(names.intersection(result.missing_keys))
        load_audit.append({'module':type(module).__name__,'missing_parameters':missing,'missing_keys':list(result.missing_keys),'unexpected_keys':list(result.unexpected_keys)})
        if missing:raise RuntimeError(f'Parameters missing at initialization: {missing[:10]}')
        return result
    torch.nn.Module.load_state_dict=checked_load
    try:
        model=TrainableHarmonizer(pretrained_path=None,timestep=250,use_sched=True,
            train_full_unet=True,freeze_vae=False,vae_skip_connection=False,
            batch_size=1,device=torch.device(device),dtype=torch.bfloat16)
    finally:
        upstream.get_pipeline_config=original_config
        torch.nn.Module.load_state_dict=original_load
    if cfg['parameter_dtype']=='float32':
        model.unet.float();model._inner_vae().float()
    elif cfg['parameter_dtype']!='bfloat16':raise ValueError('Unsupported parameter dtype')
    if initial:
        state=torch.load(initial,map_location='cpu',weights_only=False,mmap=True)
        mapped={('dit.'+k[4:] if k.startswith('net.') else k):v for k,v in state['state_dict_unet'].items() if not k.startswith(('net_ema.','dit_ema.'))}
        for name,module,values in [('unet',model.unet,mapped),('vae',model._inner_vae(),state['state_dict_vae'])]:
            result=module.load_state_dict(values,strict=False)
            missing=set(dict(module.named_parameters())).intersection(result.missing_keys)
            if missing or result.unexpected_keys:raise RuntimeError(f'Invalid {name} branch checkpoint: {missing}, {result.unexpected_keys}')
            load_audit.append({'module':name,'missing_parameters':sorted(missing),'missing_keys':list(result.missing_keys),'unexpected_keys':list(result.unexpected_keys)})
        del state
    # Register the plain tokenizer wrapper's trainable module for DDP too.
    model.trainable_vae=model._inner_vae()
    model.decode_current_only=cfg.get('decode_current_only',False)
    model.set_train()
    expected={id(p) for module in (model.unet,model._inner_vae()) for p in module.parameters()}
    if {id(p) for p in model.parameters()}!=expected:raise RuntimeError('Top-level parameter coverage incomplete')
    parameter_audit=[{'name':n,'shape':list(p.shape),'numel':p.numel(),'dtype':str(p.dtype),'requires_grad':p.requires_grad} for n,p in model.named_parameters()]
    if any(p.requires_grad for n,p in model._inner_vae().named_parameters() if 'time_conv' in n):raise RuntimeError('time_conv unexpectedly trainable')
    return model,{'loads':load_audit,'parameters':parameter_audit,'total_parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'initial_checkpoint_sha256':sha(initial) if initial else None,'initialization':'branch_checkpoint' if initial else 'foundation_only_no_Harmonizer_weights_loaded'}

@contextmanager
def generation_mode(model,seed):
    modes=[(m,m.training) for m in model.modules()]
    flags=[(p,p.requires_grad) for p in model.parameters()]
    python_rng=random.getstate();numpy_rng=np.random.get_state()
    device=next(model.parameters()).device
    try:
        with torch.random.fork_rng(devices=[device.index] if device.type=='cuda' else []):
            torch.manual_seed(seed);random.seed(seed);np.random.seed(seed%(2**32))
            model.eval()
            with torch.no_grad():yield
    finally:
        for m,training in modes:m.training=training
        random.setstate(python_rng);np.random.set_state(numpy_rng)
        if any(p.requires_grad!=flag for p,flag in flags):raise RuntimeError('Rollout changed parameter gradient flags')
        if hasattr(model._inner_vae(),'clear_cache'):model._inner_vae().clear_cache()

def self_history(model,inputs,seed,size=(1024,576)):
    assert inputs.shape==(9,3,size[1],size[0])
    outputs=[];device=next(model.parameters()).device
    with generation_mode(model,seed):
        for t in range(8):
            frames=[inputs[t]] if t<4 else [inputs[t],*reversed(outputs[-4:])]
            source=torch.stack(frames,dim=1)[None].to(device,dtype=torch.bfloat16)
            with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(source)
            if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite generated history')
            outputs.append(history_roundtrip(prediction[0,:,0],size=size))
    return torch.stack(list(reversed(outputs[-4:])),dim=1)

class Samples(torch.utils.data.Dataset):
    def __init__(self,manifest,entries,single=False,size=(1024,576)):
        self.records=load_rows(manifest);self.entries=entries;self.single=single;self.size=size

    def __len__(self):return len(self.entries)

    def __getitem__(self,i):
        entry=self.entries[i];record=self.records[entry['index']]
        frames=[record] if self.single else record['frames']
        return {'inputs':torch.stack([rgb_tensor(r['paths']['input'],self.size) for r in frames]),
                'gt':torch.stack([rgb_tensor(r['paths']['gt'],self.size) for r in frames]),
                'entry':entry,'identity':record.get('window_id',record.get('source_exposure_id'))}
