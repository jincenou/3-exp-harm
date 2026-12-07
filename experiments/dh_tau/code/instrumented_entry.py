"""Observe sigma and DiT time without changing frozen inference code or outputs.

Sidecar evidence binds each newly committed prediction to its live hook event.
Historical records are audited by their saved identities, not retroactively
represented as individually hooked predictions.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import time
import torch
import core

target=sys.argv[1];sys.argv=sys.argv[1:]
path=Path(os.environ['DH_TIMESTEP_AUDIT_LOG']);path.parent.mkdir(parents=True,exist_ok=True)
log=path.open('a',buffering=1)
run_id=f'{os.getpid()}_{time.time_ns()}'
event_index=0
last=None

def emit(event):
    log.write(json.dumps(dict(run_id=run_id,**event),allow_nan=False)+'\n')

emit(dict(event='start',target=target,args=sys.argv[1:],code_sha256=core.sha(__file__),
          target_sha256=core.sha(core.ROOT/target),core_sha256=core.sha(core.ROOT/'code/core.py'),
          protocol_sha256=core.sha(core.ROOT/'audit/protocol.json')))
original_build=core.build
def build(tau=250):
    model=original_build(tau)
    original_denoise=model.unet.denoise
    def denoise(*args,**kwargs):
        global last,event_index
        sigma=kwargs['sigma']
        expected=model.timesteps.to(dtype=kwargs['xt_B_C_T_H_W'].dtype)/1000
        assert torch.equal(sigma,expected)
        assert torch.all(model.timesteps==model.timesteps_int)
        event_index+=1
        last=dict(event='prediction',index=event_index,tau=model.timesteps_int,
                  sigma_actual=sigma.detach().float().cpu().tolist(),sigma_dtype=str(sigma.dtype),
                  input_shape=list(kwargs['xt_B_C_T_H_W'].shape),dit_calls=0)
        result=original_denoise(*args,**kwargs)
        assert last['dit_calls']==1 and 'dit_time_actual' in last
        emit(last)
        return result
    def pre(module,args,kwargs):
        t=kwargs['timesteps_B_T'];last['dit_time_actual']=t.detach().float().cpu().tolist()
        last['dit_time_dtype']=str(t.dtype)
    def post(*unused):last['dit_calls']+=1
    model.unet.denoise=denoise
    model.unet.dit.register_forward_pre_hook(pre,with_kwargs=True)
    model.unet.dit.register_forward_hook(post)
    return model

original_save=core.save_json
def save_json(destination,value):
    original_save(destination,value)
    if isinstance(value,dict) and {'id','tau','dit_calls','image_sha256'}<=value.keys():
        reused=value.get('inference_reused')
        if reused:
            emit(dict(event='reused_row',id=value['id'],tau=value['tau'],record=str(destination),source=reused))
        else:
            assert last is not None and value['tau']==last['tau']
            emit(dict(event='row_commit',id=value['id'],tau=value['tau'],prediction_index=last['index'],
                      record=str(destination),record_sha256=core.sha(destination),image_sha256=value['image_sha256'],
                      sigma_actual=last['sigma_actual'],dit_time_actual=last['dit_time_actual']))

core.build=build
core.save_json=save_json
runpy.run_path(target,run_name='__main__')
emit(dict(event='complete'))
