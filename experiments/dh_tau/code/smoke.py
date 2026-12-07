"""Live sigma/DiT hooks, 250→750→250, frozen parameter and old B0 equivalence."""
import csv
import importlib.metadata
import inspect
import json
import platform
import time
import hashlib
import torch
import lpips
import numpy as np
from PIL import Image
from core import *

def params_hash(model):
    d=hashlib.sha256()
    for n,p in model.named_parameters():
        d.update(n.encode());d.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return d.hexdigest()

def main():
    torch.set_num_threads(4)
    assert sha(WEIGHTS)=='6e65e9ec33019a49f7f0d15f81f5e089c2527e131bd5339d6a14f9b3531db524'
    old=Path('/mnt/ojc/workplace2/dh_moe')
    sample_id=json.loads((old/'baseline/summary.json').read_text())['ids'][0]
    r=next(r for r in map(json.loads,(ROOT/'audit/test.jsonl').read_text().splitlines()) if r['exposure_id']==sample_id)
    validate_source(r)
    model=build(250);initial_hash=params_hash(model)
    perceptual=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    source=load_image(r['paths']['input'])[None,:,None].cuda().to(torch.bfloat16)
    gt=load_image(r['paths']['gt'])[None].cuda()
    events=[];current={};latent=[None]
    original=model.unet.denoise
    def denoise(*args,**kwargs):
        s=kwargs['sigma'];current['sigma_actual']=s.detach().float().cpu().tolist();current['sigma_dtype']=str(s.dtype)
        latent[0]=kwargs['xt_B_C_T_H_W'].detach()
        current['latent_shape']=list(latent[0].shape)
        return original(*args,**kwargs)
    model.unet.denoise=denoise
    def pre(module,args,kwargs):
        bound=inspect.signature(module.forward).bind(*args,**kwargs)
        vals=bound.arguments
        current['dit_tensor_arguments']={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in vals.items() if isinstance(v,torch.Tensor)}
        t=vals['timesteps_B_T'];current['dit_time_actual']=t.detach().float().cpu().tolist();current['dit_time_dtype']=str(t.dtype)
        x=vals.get('x_B_C_T_H_W', vals.get('xt_B_C_T_H_W'))
        if x is None:
            x=next(v for v in vals.values() if isinstance(v,torch.Tensor) and v.shape==latent[0].shape)
        s=torch.tensor(current['sigma_actual'],device=x.device,dtype=latent[0].dtype)
        expected=latent[0]/(1+s.reshape(-1,1,1,1,1))
        current['dit_input_scale_formula_max_abs_error']=float((x-expected).abs().max())
        current['dit_input_mean']=float(x.float().mean());current['dit_input_std']=float(x.float().std())
    def post(*unused):current['dit_calls']=current.get('dit_calls',0)+1
    model.unet.dit.register_forward_pre_hook(pre,with_kwargs=True)
    model.unet.dit.register_forward_hook(post)
    outs=[]
    with torch.inference_mode():
        for index,t in enumerate([250,750,250,50,100,175,350,500]):
            current={};set_tau(model,t);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):out=model(source).squeeze(2)
            torch.cuda.synchronize()
            assert current['dit_calls']==1 and torch.isfinite(out).all()
            expected_sigma=float(torch.tensor(t,device='cuda',dtype=torch.bfloat16)/1000)
            assert current['sigma_actual']==[expected_sigma]
            actual_t=float(torch.tensor(current['dit_time_actual']).flatten()[0])
            assert abs(actual_t-expected_sigma/(1+expected_sigma))<0.003
            im=ROOT/'audit/smoke_images'/f'{index}_tau_{t}.png';save_image(out[0],im)
            current.update(tau=t,timesteps_int=model.timesteps_int,sigma_theoretical=t/1000,
                           u_theoretical=t/(1000+t),seconds=time.perf_counter()-start,
                           peak_gpu_bytes=torch.cuda.max_memory_allocated(),image_sha256=sha(im),**metrics(out,gt,perceptual))
            events.append(current);outs.append(out.detach().float().cpu())
    repeat=float((outs[0]-outs[2]).abs().max());assert repeat==0
    final_hash=params_hash(model);assert final_hash==initial_hash
    baseline=old/'baseline'/sample_id/'B0.png'
    with Image.open(baseline) as ref, Image.open(ROOT/'audit/smoke_images/0_tau_250.png') as now:
        delta=np.asarray(now).astype(int)-np.asarray(ref).astype(int)
    assert np.max(np.abs(delta))==0,'Current 250 does not reproduce saved B0'
    old_metric=next(x for x in csv.DictReader((old/'baseline/metrics.csv').open()) if x['id']==sample_id)
    metric_delta={k:events[0][k]-float(old_metric[k]) for k in ('lpips','psnr','ssim')}
    assert max(abs(v) for v in metric_delta.values())<1e-6
    env=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
             packages={k:importlib.metadata.version(k) for k in ('lpips','torchmetrics','Pillow','numpy')},
             gpu=str(torch.cuda.get_device_properties(0)),gpu_uuid=str(torch.cuda.get_device_properties(0).uuid))
    perceptual_path=Path(lpips.__file__).parent/'weights/v0.1/vgg.pth'
    scaling_source=inspect.getfile(type(model.unet.denoiser_scaling)) if hasattr(model.unet,'denoiser_scaling') else None
    protocol=dict(grid=GRID,primary='unclipped VGG LPIPS, mean of per-scene means',seed=42,history_frames=0,batch=1,
                  model_weights=str(WEIGHTS),weights_sha256=sha(WEIGHTS),frozen_parameters_sha256=initial_hash,
                  wrapper_sha256=sha(ROOT/'code/pix2pix_turbo_harmonizer.py'),preprocessing='PIL RGB LANCZOS full image 1024x576, [-1,1]',
                  inference='BF16 autocast; one DiT; no explicit added noise; scheduler unused',
                  metric='FP32 LPIPS VGG v0.1, predicted clamp [-1,1]; PSNR/SSIM [0,1]',
                  image_saving='round uint8 PNG 1024x576; metrics before saving/quantization',
                  vgg_backbone_sha256=sha(ROOT/'cache/torch/hub/checkpoints/vgg16-397923af.pth'),
                  lpips_weights_sha256=sha(perceptual_path),environment=env,
                  tau_mapping='sigma=tau/1000; u=sigma/(1+sigma); c_in=c_skip=1-u, c_out=-u, DiT time=u',
                  source_scaling_file=scaling_source,metric_source_sha256=sha(ROOT/'code/core.py'),
                  image='sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624')
    save_json(ROOT/'audit/protocol.json',protocol)
    result=dict(status='passed',sample_id=sample_id,events=events,repeat_250_max_abs_error=repeat,
                old_b0_png_max_abs_error=int(np.max(np.abs(delta))),old_b0_metric_delta=metric_delta,
                changed_750_vs_250_max_abs_error=float((outs[1]-outs[0]).abs().max()),
                frozen_before=initial_hash,frozen_after=final_hash,protocol_sha256=sha(ROOT/'audit/protocol.json'),
                code_sha256=sha(__file__),note='Test sample used only for engineering parity, never for tau selection')
    save_json(ROOT/'audit/smoke.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
