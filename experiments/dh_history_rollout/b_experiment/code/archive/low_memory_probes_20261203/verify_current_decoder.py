"""Check the causal current-frame decoder against full upstream decoding."""
import argparse
import json
import time
from pathlib import Path
import torch
from b_model import ROOT, build, save_json, rgb_tensor, load_rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text());torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(cfg['max_memory_fraction'])
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    model,audit=build(cfg)
    results=[]
    for frames in (1,5):
        x=torch.randn(1,3,frames,64,96,device='cuda',dtype=torch.bfloat16)
        reference=None;expected=None
        for optimized in (False,True):
            model.zero_grad(set_to_none=True);model.decode_current_only=optimized
            torch.manual_seed(123)
            with torch.autocast('cuda',dtype=torch.bfloat16):y=model(x)
            current=y[:,:,:1]
            current.float().square().mean().backward()
            if not optimized:
                expected=current.detach().cpu()
                reference={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
            else:
                assert torch.equal(expected,current.detach().cpu()),'Current output differs'
                names={n for n,p in model.named_parameters() if p.grad is not None}
                assert names==set(reference),'Gradient support differs'
                diff=norm=0.;maximum=0.
                for n,p in model.named_parameters():
                    if p.grad is None:continue
                    ref=reference[n].float();delta=p.grad.detach().cpu().float()-ref
                    diff+=delta.square().sum().item();norm+=ref.square().sum().item()
                    maximum=max(maximum,delta.abs().max().item()/max(ref.abs().max().item(),1e-7))
                relative=(diff/max(norm,1e-30))**.5
                # BF16 reductions can differ when zero-gradient future frames
                # disappear. Also check the decoder Jacobian separately in FP32.
                assert relative<.01,(relative,maximum)
                results.append({'input_frames':frames,'shape':[64,96],'current_output_exact':True,
                    'gradient_relative_l2':relative,'gradient_max_scaled_error':maximum,'gradient_tensor_count':len(names)})
            del y,current
        del reference,expected,x
    model.zero_grad(set_to_none=True)
    original_dtype=model.vae.model.dtype
    model.vae.model.dtype=torch.float32
    z=torch.randn(1,16,2,8,12,device='cuda',dtype=torch.float32,requires_grad=True)
    for optimized in (False,True):
        model.zero_grad(set_to_none=True);z.grad=None;model.decode_current_only=optimized
        with torch.autocast('cuda',enabled=False):y=model.vae_decode(z)
        y[:,:,:1].square().mean().backward()
        grads={n:p.grad.detach().cpu().clone() for n,p in model._inner_vae().named_parameters() if p.grad is not None}
        grads['input_latent']=z.grad.detach().cpu().clone()
        if not optimized:
            reference=grads;expected=y[:,:,:1].detach().cpu()
        else:
            assert torch.equal(expected,y.detach().cpu()),'FP32 decoder output differs'
            assert grads.keys()==reference.keys()
            delta=sum((grads[k]-reference[k]).square().sum().item() for k in grads)
            norm=sum(reference[k].square().sum().item() for k in grads)
            fp32_relative=(delta/max(norm,1e-30))**.5
            assert fp32_relative<1e-5,fp32_relative
        del y
    del grads,reference,expected,z
    model.vae.model.dtype=original_dtype
    model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    record=load_rows(ROOT/'data/windows_W9.jsonl')[0]
    source=torch.stack([rgb_tensor(record['frames'][i]['paths']['input']) for i in [8,7,6,5,4]],dim=1)[None].cuda().to(torch.bfloat16)
    model.eval()
    with torch.no_grad():
        for optimized in (False,True):
            model.decode_current_only=optimized;torch.manual_seed(456)
            with torch.autocast('cuda',dtype=torch.bfloat16):y=model(source)
            if not optimized:expected=y[:,:,:1].detach().cpu()
            else:assert torch.equal(expected,y.detach().cpu()),'Native current-frame output differs'
            del y
    save_json(ROOT/'audit/current_decoder_equivalence.json',{'status':'passed','small_gradient_tests':results,
        'native_1024x576_T5_current_output_exact':True,'FP32_decoder_and_input_gradient_relative_l2':fp32_relative,
        'acceptance':'Exact current outputs; FP32 decoder Jacobian relative L2 <1e-5; whole-model BF16 gradient relative L2 <1%. Per-tensor scaled BF16 errors reported without an exact-gradient claim.',
        'interpretation':'Decode current causal frame only; preserve video mean/std when latent length was >1. Full context still enters VAE encoder and DiT. No future decoded frame enters the existing loss.','initialization_audit':audit['initialization']})
    print(json.dumps(results),flush=True)

if __name__=='__main__':main()
