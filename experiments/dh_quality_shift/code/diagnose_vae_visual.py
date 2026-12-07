"""Small post-hoc visual diagnostic: frozen VAE round trips, no DiT calls."""
import json, time, hashlib
from pathlib import Path
import torch
import core

ROOT = Path('/mnt/ojc/workplace2/dh_quality_shift')
OUT = ROOT/'review/visual_diagnosis_20261203/vae_control'
def read(p): return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    plan=read(ROOT/'audit/visual_cases.json')
    samples=[]
    for i,q in [(1,'5k'),(3,'production')]:
        c=plan['cases'][i-1]
        samples.append(dict(name=f'A{i:02d}_{q}',source=c['row']['versions'][q],key=c['row']['key'],version=q))
    for stem in ['0046820362e83a0d8c666e7b','0015c75e9475868a8ed7ad80']:
        c=read(ROOT/'runs/next50/external/rows'/f'{stem}_production.json')
        samples.append(dict(name=f'next50_{stem}',source=c['source'],key=c['key'],version='production'))
    for s in samples:
        for role in ['input','gt']:
            assert sha(s['source'][role])==s['source'][role+'_sha256']
    model=core.build(250)
    calls=[]
    def dit_hook(*args): calls.append(True)
    handle=model.unet.dit.register_forward_hook(dit_hook)
    results=[]
    start=time.time()
    with torch.inference_mode():
        for s in samples:
            for role in ['input','gt']:
                x=core.load_image(s['source'][role])[None,:,None].cuda().to(torch.bfloat16)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z=model.vae_encode(x)
                    y=model.vae_decode(z)
                assert torch.isfinite(y).all()
                out=OUT/f"{s['name']}_{role}_vae.png"
                core.save_image(y[0,:,0],out)
                original=core.load_image(s['source'][role]).cuda()
                err=(y[0,:,0].float().clamp(-1,1)-original)/2
                row=dict(name=s['name'],key=s['key'],version=s['version'],role=role,
                         source=s['source'][role],source_sha256=s['source'][role+'_sha256'],
                         file=str(out),sha256=sha(out),latent_shape=list(z.shape),
                         round_trip_psnr_db=float(-10*torch.log10(err.square().mean().clamp_min(1e-12))))
                results.append(row)
                print(json.dumps(dict(name=s['name'],role=role,status='saved')),flush=True)
    handle.remove()
    assert len(calls)==0
    result=dict(status='complete',purpose='Post-hoc selected-case diagnostic, not a full benchmark.',
                model_weights=str(core.WEIGHTS),weights_sha256=sha(core.WEIGHTS),
                script_sha256=sha(__file__),core_sha256=sha(core.__file__),
                preprocessing='PIL RGB LANCZOS 1024x576, [-1,1], BF16 same frozen VAE',
                model_training=False,dit_calls=0,history=0,seconds=time.time()-start,
                psnr_definition='Round-trip compared to its own resized source, not restoration quality against GT.',
                results=results)
    (OUT/'receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',images=len(results),dit_calls=0)),flush=True)
if __name__=='__main__': main()

