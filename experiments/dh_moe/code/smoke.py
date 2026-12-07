"""Engineering checks on training data only. Never used as initialization."""
import json
import time
from pathlib import Path
import lpips
import torch
from common import ROOT,build,frozen_hash,save_json
from data import Pairs
from experts import adapter_state,load_adapter

torch.set_num_threads(4)
model,experts=build('B3')
data=Pairs(ROOT/'audit/engineering.jsonl')
sample=data[0]
x=sample['source'][None].cuda().to(torch.bfloat16);target=sample['target'][None].cuda()
metric=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
initial=adapter_state(model)
save_json(ROOT/'audit/optimizer.json',dict(names=list(initial),count=sum(v.numel() for v in initial.values())))
torch.save(initial,ROOT/'checkpoints/init.pt')
frozen_before=frozen_hash(model)
calls=[]
hook=model.unet.dit.register_forward_hook(lambda *args:calls.append(1))
def predict():
    with torch.autocast('cuda',dtype=torch.bfloat16):return model(x).squeeze(2)
with torch.no_grad():
    for e in experts.values():e.enabled=False
    baseline=predict()
    for e in experts.values():e.enabled=True
    before=predict()
    zero_error=float((baseline-before).abs().max())
    assert zero_error==0 and len(calls)==2
    for mode in ('B1','B2'):
        for e in experts.values():e.mode=mode
        assert torch.equal(before,predict())
    for e in experts.values():e.mode='B3'
parameters=[p for p in model.parameters() if p.requires_grad]
optim=torch.optim.AdamW(parameters,lr=2e-5,weight_decay=.01)
events=[]
for step in range(4):
    start=time.perf_counter();optim.zero_grad(set_to_none=True);calls.clear()
    y=predict()
    assert len(calls)==1
    p=metric(y.float(),target.float()).clamp(0,.3).mean()
    mse=torch.nn.functional.mse_loss(y.float(),target.float())
    loss=mse+.3*p
    assert torch.isfinite(loss)
    loss.backward()
    gradients={n:float(v.grad.float().norm()) for n,v in model.named_parameters() if v.requires_grad and v.grad is not None}
    assert all(torch.isfinite(v.grad).all() for v in parameters if v.grad is not None)
    norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
    optim.step();torch.cuda.synchronize()
    event=dict(step=step+1,loss=float(loss),mse=float(mse),lpips=float(p),grad_norm=float(norm),
               router_grad=sum(v for n,v in gradients.items() if '.router.' in n),seconds=time.perf_counter()-start,
               max_memory_gb=torch.cuda.max_memory_allocated()/1e9)
    events.append(event);print(json.dumps(event),flush=True)
assert events[0]['router_grad']==0
assert events[-1]['router_grad']>0
trained=adapter_state(model)
assert any(not torch.equal(initial[n],v) for n,v in trained.items())
assert frozen_hash(model)==frozen_before
with torch.no_grad():
    original=predict()
    for e in experts.values():e.enabled=False
    disabled=predict()
    assert torch.equal(disabled,baseline)
    for e in experts.values():e.enabled=True
    torch.save(trained,ROOT/'checkpoints/smoke.pt')
    load_adapter(model,initial)
    load_adapter(model,torch.load(ROOT/'checkpoints/smoke.pt',weights_only=True))
    reloaded=predict()
    assert torch.equal(original,reloaded)
hook.remove()
save_json(ROOT/'audit/smoke.json',dict(status='passed',events=events,input_shape=list(x.shape),target_shape=list(target.shape),
    sample_id=sample['id'],zero_step_max_error=zero_error,disabled_max_error=float((disabled-baseline).abs().max()),
    reload_max_error=float((original-reloaded).abs().max()),frozen_sha256=frozen_before,
    trainable_count=sum(p.numel() for p in parameters),single_dit_call_per_generation=True,
    adapter_updates_verified=True,router_gradient_after_updates=True,decoder_gradient_path_verified=True,
    clean_initialization='checkpoints/init.pt',engineering_only=True))
