"""Real Harmonizer forward equivalence, whole-image dispatch and gradient checks."""
import json
import torch
from .model import ROOT,CODE,Pairs,build,save_json,frozen_hash
from .adapters import LowRank,adapter_state,load_adapter,common_state,set_route
from .trace import SingleStepTrace

def main():
    torch.set_num_threads(2)
    cfg=json.loads((CODE/'configs/common.json').read_text());model,modules=build(cfg)
    data=Pairs(ROOT/'data/train.jsonl');item=data[0];x=item['source'][None].cuda().to(torch.bfloat16)
    model.eval();trace=SingleStepTrace(model);evidence={}
    def predict():
        trace.reset()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):y=model(x).float()
        event=trace.result();return y,event
    for m in modules.values():m.enabled=False
    base,event=predict();repeat,_=predict();evidence['baseline_repeat_max_abs']=float((base-repeat).abs().max())
    for m in modules.values():m.enabled=True
    zero,_=predict();evidence['zero_increment_max_abs']=float((base-zero).abs().max())
    if evidence['zero_increment_max_abs']!=0:raise RuntimeError('Zero increment does not reproduce baseline')
    # Nonzero factors exercise real bank copying and rank expansion, without training.
    with torch.no_grad():
        for i,m in enumerate(modules.values()):
            g=torch.Generator(device=m.b.device).manual_seed(123+i)
            m.b.copy_(torch.randn(m.b.shape,generator=g,device=m.b.device)*.001)
    state=adapter_state(model);common,_=predict();backbone=frozen_hash(model)
    def replace(mode,rank):
        nonlocal modules
        new={}
        for name,m in modules.items():
            index=int(name.split('.')[3]);layer=LowRank(m.base,rank,rank,mode)
            model.unet.dit.blocks[index].mlp.layer2=layer;new[name]=layer
        modules=new
        load_adapter(model,common_state(state,mode,rank,8,rank,42))
    replace('static',16);expanded,_=predict();evidence['rank16_prediction_max_abs']=float((common-expanded).abs().max())
    # Verify full matrices independently in FP32, including all four real dimensions.
    wide=adapter_state(model);errors={}
    for name in sorted(k[:-2] for k in state if k.endswith('.a')):
        errors[name]=float((state[name+'.b']@state[name+'.a']-wide[name+'.b']@wide[name+'.a']).abs().max())
    evidence['rank16_matrix_max_abs']=errors
    if max(errors.values())>1e-6:raise RuntimeError('Rank expansion changes FP32 update')
    if evidence['rank16_prediction_max_abs']>2/255:raise RuntimeError('Rank expansion exceeds BF16 numerical tolerance')
    replace('bank',8);gradients={}
    for route in (0,1):
        set_route(model,route);out,_=predict();delta=float((common-out).abs().max());evidence[f'bank_{route}_prediction_max_abs']=delta
        if delta!=0:raise RuntimeError('Copied expert does not reproduce common adapter')
        model.zero_grad(set_to_none=True);trace.reset()
        with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(x).squeeze(2)
        loss=(pred.float()-item['target'][None].cuda()).square().mean();loss.backward();trace.result()
        values={}
        for name,m in modules.items():
            inactive=m.experts[1-route];active=m.experts[route]
            if inactive.a.grad is not None or inactive.b.grad is not None:raise RuntimeError('Inactive expert received gradient')
            if active.b.grad is None or not torch.isfinite(active.b.grad).all() or active.b.grad.norm()==0:raise RuntimeError('Active expert has no valid gradient')
            values[name]=float(active.b.grad.norm())
        gradients[str(route)]=values
    if frozen_hash(model)!=backbone:raise RuntimeError('Backbone changed during engineering check')
    trace.close()
    evidence.update(status='passed',actual_forward=event,bank_gradient_norms=gradients,
                    backbone_unchanged=True,scope='one real training input; all four real projection matrices; both whole-image routes; actual single-step forward/backward')
    save_json(ROOT/'audit/equivalence.json',evidence);print(json.dumps(evidence),flush=True)

if __name__=='__main__':main()
