"""Inference-only interventions at the observed AdaLN/FFN residual injection.

The training adapter is unchanged. Norm matching uses measured BF16 block
increments relative to the same-input no-adapter branch, then restores the
same-input c=1 branch direction while retaining its local strength. This makes
uniform relative routing an exact null intervention, including BF16 arithmetic.
"""
import torch
from torch.nn import functional as F

LAYERS=(4,9,14,19)


def norm_match(base_output, actual_output, direction, threshold, iterations=14):
    """Return a BF16 intervention and measured applicability/matching errors.

    base_output is the actual same-input block result with this adapter removed.
    direction is the measured c=1 increment with local s retained (in real
    arithmetic s*g*Bz). No GT is accessed.
    """
    base=base_output.float();actual=actual_output.float()
    target=(actual-base).norm(dim=-1,keepdim=True)
    dnorm=direction.norm(dim=-1,keepdim=True)
    eligible=(dnorm>threshold)&(target>0)&torch.isfinite(dnorm)&torch.isfinite(target)
    ratio=torch.zeros_like(target)
    ratio[eligible]=target[eligible]/dnorm[eligible]
    low=torch.zeros_like(ratio);high=2*ratio

    def candidate(scale):
        value=(base+scale*direction).to(actual_output.dtype)
        return value,(value.float()-base).norm(dim=-1,keepdim=True)

    for _ in range(8):
        _,upper_norm=candidate(high)
        expand=eligible&(upper_norm<target)
        if not expand.any():break
        high=torch.where(expand,high*2,high)
    _,upper_norm=candidate(high)
    bracketed=eligible&(upper_norm>=target)
    for _ in range(iterations):
        mid=(low+high)*.5
        _,value_norm=candidate(mid)
        below=value_norm<target
        low=torch.where(below,mid,low);high=torch.where(below,high,mid)
    lo,ln=candidate(low);hi,hn=candidate(high)
    choose_lo=(ln-target).abs()<=(hn-target).abs()
    selected=torch.where(choose_lo,lo,hi)
    output=torch.where(bracketed,selected,actual_output)
    achieved=(output.float()-base).norm(dim=-1,keepdim=True)
    errors=(achieved[bracketed]-target[bracketed]).abs()/target[bracketed]
    cosine=((actual-base)*direction).sum(-1,keepdim=True)
    cosine=cosine[bracketed]/(target[bracketed]*dnorm[bracketed])
    stats={'tokens':target.numel(),'eligible_tokens':int(eligible.sum()),'matched_tokens':int(bracketed.sum()),
        'near_zero_direction_tokens':int((dnorm<=threshold).sum()),'zero_actual_increment_tokens':int((target==0).sum()),
        'unbracketed_tokens':int((eligible&~bracketed).sum()),'invalid_positions_preserve_original':True,
        'threshold':threshold,'search_iterations':iterations,
        'post_quantization_relative_norm_error_mean':float(errors.mean()) if errors.numel() else None,
        'post_quantization_relative_norm_error_p95':float(torch.quantile(errors,.95)) if errors.numel() else None,
        'post_quantization_relative_norm_error_max':float(errors.max()) if errors.numel() else None,
        'matched_within_1pct':int((errors<=.01).sum()),
        'original_vs_unmodulated_direction_cosine_mean':float(cosine.mean()) if cosine.numel() else None,
        'actual_increment_norm_mean':float(target.mean())}
    return output,stats


class Interventions:
    """Observe actual module outputs; alter only requested frozen-model outputs."""
    def __init__(self, model, mode='normal', layers=LAYERS, thresholds=None, null_relative=False):
        if mode not in ('normal','uniform','global','shift','matched_norm'):
            raise ValueError('Unknown mechanism intervention')
        self.mode=mode;self.selected=set(layers);self.thresholds=thresholds
        self.handles=[];self.state={};self.results={};self.direction_norms={};self.maps={}
        if mode=='matched_norm' and thresholds is None:
            raise ValueError('Norm intervention requires training-calibrated thresholds')
        for index in LAYERS:
            wrapped=model.unet.dit.blocks[index]
            block=wrapped._checkpoint_wrapped_module
            module=block.mlp.layer2
            module.capture=True
            module.intervention=mode if index in self.selected and mode in ('uniform','global','shift') else 'normal'
            if null_relative:module.intervention='uniform'
            self.handles.append(block.register_forward_pre_hook(self._pre(index,block),with_kwargs=True))
            self.handles.append(block.adaln_modulation_mlp.register_forward_hook(self._gate(index,block)))
            self.handles.append(block.layer_norm_mlp.register_forward_pre_hook(self._before_mlp(index)))
            self.handles.append(module.register_forward_hook(self._projection(index)))
            self.handles.append(block.register_forward_hook(self._after(index)))

    def reset(self):
        self.state.clear();self.results.clear();self.direction_norms.clear();self.maps.clear()

    def _pre(self,index,block):
        def hook(module,args,kwargs):
            extra=kwargs.get('adaln_lora_B_T_3D')
            if len(args)>4:extra=args[4]
            if block.use_adaln_lora and extra is None:raise RuntimeError('Missing actual AdaLN low-rank condition')
            self.state[index]={'extra':extra}
        return hook

    def _gate(self,index,block):
        def hook(module,args,output):
            value=output+self.state[index]['extra'] if block.use_adaln_lora else output
            self.state[index]['gate']=value.chunk(3,dim=-1)[2][:,:,None,None,:]
        return hook

    def _before_mlp(self,index):
        def hook(module,args):self.state[index]['residual_input']=args[0]
        return hook

    def _projection(self,index):
        def hook(module,args,output):
            h=args[0];state=self.state[index]
            base=module.base(h)
            z=F.linear(h,module.a)
            gate=state['gate']
            data=module.last
            strength=data['strength'];relative=data['relative'];prob=data['probabilities']
            uniform_z=(z.float()*strength).to(z.dtype)
            uniform_delta=F.linear(uniform_z,module.b)*module.scale
            state.update(base_projection=base,normal_projection=output,uniform_projection=base+uniform_delta)
            self.maps[index]={'strength':strength.detach().cpu(),'relative':relative.detach().cpu()}
            component_column_norm=(gate.float().unsqueeze(-1)*module.b.float()[None,None,None,None,:,:]).norm(dim=-2)
            contributions=(strength*relative*z.float()).abs()*component_column_norm
            self.results[index]={'strength_mean':float(strength.mean()),'strength_min':float(strength.min()),
                'strength_max':float(strength.max()),'relative_mean':relative.mean((0,1,2,3)).tolist(),
                'relative_spatial_std':relative.std((1,2,3),unbiased=False).mean(0).tolist(),
                'component_injection_norm_mean':contributions.mean((0,1,2,3)).tolist(),
                'actual_input_shape':list(h.shape),'capture_uses_current_input':True}
        return hook

    def _after(self,index):
        def hook(module,args,output):
            state=self.state[index];x=state['residual_input'];gate=state['gate']
            expected=x+gate*state['normal_projection']
            if not torch.equal(output,expected):
                raise RuntimeError('Actual block output differs from observed FFN/AdaLN injection')
            base=x+gate*state['base_projection']
            uniform=x+gate*state['uniform_projection']
            direction=uniform.float()-base.float()
            self.direction_norms[index]=direction.norm(dim=-1).detach().cpu()
            actual_increment=output.float()-base.float()
            self.results[index]['actual_injected_increment_norm_mean']=float(actual_increment.norm(dim=-1).mean())
            if self.mode=='matched_norm' and index in self.selected:
                replacement,stats=norm_match(base,output,direction,float(self.thresholds[str(index)]))
                self.results[index]['norm_match']=stats
                return replacement
            return None
        return hook

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles.clear();self.state.clear()
