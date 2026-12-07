"""Real 1024x576 Harmonizer checks. Small updates are engineering only."""
import copy
import json
import time
from pathlib import Path
import lpips
import torch
from torch import nn
from torch.nn import functional as F
from .adapters import LowRank, adapter_state, load_adapter, enable_adapters
from .model import ROOT, CODE, Pairs, build, frozen_hash, save_json, sha
from .trace import SingleStepTrace
from .vendor.uniform_adapters import LowRank as UniformLowRank

MODES = ('static', 'strength', 'rank')


def algebra_checks():
    torch.manual_seed(117)
    h = torch.randn(2, 1, 3, 4, 16)
    errors = {}
    for mode in MODES:
        module = LowRank(nn.Linear(16, 12, bias=False), mode=mode)
        with torch.no_grad():
            module.b.normal_(std=.1)
            if module.strength is not None:
                module.strength.weight.normal_(std=.1)
            if module.router is not None:
                module.router.weight.normal_(std=.1)
        z = F.linear(h, module.a)
        coef = torch.ones_like(z) if mode == 'static' else module.coefficients(z)
        # Independent full per-token weight construction, not a second copy of forward.
        matrix = torch.einsum('...r,or,ri->...oi', coef, module.b, module.a)
        reference = module.base(h) + torch.einsum('...oi,...i->...o', matrix, h) * module.scale
        actual = module(h)
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(actual[:1], module(h[:1]), atol=2e-6, rtol=2e-6)
        if module.router is not None:
            module.capture = True
            module(h)
            torch.testing.assert_close(module.last['probabilities'].sum(-1), torch.ones(h.shape[:-1]))
            shared = module.shared_rank
            torch.testing.assert_close(module.last['relative'][..., shared:].mean(-1), torch.ones(h.shape[:-1]))
            normal_strength = module.last['strength'].clone()
            module.intervention = 'uniform'
            uniform = module(h)
            torch.testing.assert_close(module.last['relative'], torch.ones_like(z))
            torch.testing.assert_close(module.last['strength'], normal_strength)
            torch.testing.assert_close(uniform, module.base(h) + F.linear(z * normal_strength, module.b) * module.scale)
            module.intervention = 'global'
            assert torch.isfinite(module(h)).all()
            module.intervention = 'shift'
            assert torch.isfinite(module(h)).all()
        errors[mode] = float((actual-reference).abs().max())
    return errors


def main():
    torch.set_num_threads(4)
    checks = algebra_checks()
    cfg = json.loads((CODE / 'configs/static.json').read_text())
    checkpoint = Path('/mnt/ojc/workplace2/dh_scene/runs/G_continue/final.pt')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['adapter']
    model, modules = build(cfg)
    load_adapter(model, state)
    trace = SingleStepTrace(model)
    frozen = frozen_hash(model)
    sample = Pairs('/mnt/ojc/workplace2/dh_scene/data/train.jsonl')[0]
    x, target = sample['source'][None].cuda().to(torch.bfloat16), sample['target'][None].cuda()
    calls = [0]
    handle = model.unet.dit.register_forward_hook(lambda *args: calls.__setitem__(0, calls[0] + 1))
    call_log = []

    def predict():
        calls[0] = 0
        trace.reset()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            value = model(x).squeeze(2)
        trace.result()
        call_log.append(calls[0])
        if calls[0] != 1:
            raise AssertionError('Prediction did not use exactly one DiT call')
        return value

    with torch.no_grad():
        uniform = predict()
        repeated = predict()
        enable_adapters(model, False)
        original = predict()
        enable_adapters(model, True)
    repeat_error = float((uniform-repeated).abs().max())
    for index in cfg['layers']:
        mlp = model.unet.dit.blocks[index].mlp
        mlp.layer2 = UniformLowRank(mlp.layer2.base)
        prefix = next(name for name,module in model.named_modules() if module is mlp.layer2)
        with torch.no_grad():
            mlp.layer2.a.copy_(state[prefix+'.a'])
            mlp.layer2.b.copy_(state[prefix+'.b'])
    with torch.no_grad():
        legacy_uniform = predict()
    legacy_error = float((legacy_uniform-uniform).abs().max())
    if legacy_error > repeat_error:
        raise AssertionError('Migrated static mode differs from the original U adapter')
    results = {}
    shapes = {}
    for mode in MODES:
        for index in cfg['layers']:
            mlp = model.unet.dit.blocks[index].mlp
            mlp.layer2 = LowRank(mlp.layer2.base, mode=mode)
        load_adapter(model, state)
        with torch.no_grad():
            output = predict()
        error = float((output-uniform).abs().max())
        if error > repeat_error:
            raise AssertionError(f'Initial equivalence failed: {mode}, {error}')
        results[mode] = dict(initial_output_max_error=error,
                            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    modules = {name: m for name,m in model.named_modules() if isinstance(m, LowRank)}
    hooks=[]
    for name, module in modules.items():
        hooks.append(module.register_forward_pre_hook(lambda mod, inputs, key=name: shapes.__setitem__(key, list(inputs[0].shape))))
    if frozen_hash(model) != frozen:
        raise AssertionError('Construction changed frozen parameters')
    parameters = [p for p in model.parameters() if p.requires_grad]
    allowed = {id(p) for m in modules.values() for n,p in m.named_parameters() if not n.startswith('base.')}
    if {id(p) for p in parameters} != allowed:
        raise AssertionError('Unexpected trainable parameters')
    optimizer = torch.optim.AdamW(parameters, lr=cfg['learning_rate'], betas=cfg['betas'], weight_decay=cfg['weight_decay'])
    metric = lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    updates = []
    for update in range(2):
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        output = predict()
        mse = F.mse_loss(output.float(), target)
        perceptual = metric(output.float(), target).clamp(0, .3).mean()
        loss = mse + .3 * perceptual
        loss.backward()
        gradients = {n:float(p.grad.norm()) if p.grad is not None else None for n,p in model.named_parameters() if p.requires_grad}
        if any(v is None or not torch.isfinite(torch.tensor(v)) for v in gradients.values()):
            raise AssertionError('Missing/nonfinite adapter gradient')
        gate_norm = sum(v for n,v in gradients.items() if '.router.' in n)
        strength_norm = sum(v for n,v in gradients.items() if '.strength.' in n)
        if gate_norm <= 0 or strength_norm <= 0:
            raise AssertionError('Gate did not receive a gradient from the real objective')
        torch.nn.utils.clip_grad_norm_(parameters, cfg['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        updates.append(dict(update=update+1,loss=float(loss),router_grad_norm_sum=gate_norm,
                            strength_grad_norm_sum=strength_norm,seconds=time.monotonic()-tick))
        print(json.dumps(updates[-1]), flush=True)
    trained = adapter_state(model)
    torch.save({'adapter':trained,'engineering_only':True,'routing_mode':'rank'}, ROOT/'audit/check.pt')
    with torch.no_grad():
        prediction = predict()
        load_adapter(model, state)
        load_adapter(model, torch.load(ROOT/'audit/check.pt',weights_only=True)['adapter'])
        reloaded = predict()
        if not torch.equal(prediction,reloaded):
            raise AssertionError('Checkpoint round trip changed output')
        enable_adapters(model,False)
        disabled = predict()
        if not torch.equal(original, disabled):
            raise AssertionError('Disabled adapter did not recover original')
    if frozen_hash(model) != frozen:
        raise AssertionError('Optimizer modified the frozen backbone')
    handle.remove()
    for hook in hooks:
        hook.remove()
    receipt = dict(passed=True,engineering_only=True,formal_quality_unmeasured=True,
                   algebra_max_errors=checks,uniform_checkpoint=str(checkpoint),uniform_sha256=sha(checkpoint),
                   official_sha256=cfg['checkpoint_sha256'],sample_id=sample['pair_id'],split='train',
                   repeat_max_error=repeat_error,variants=results,actual_layer_inputs=shapes,
                   legacy_uniform_max_error=legacy_error,actual_denoiser_event=trace.result(),
                   updates=updates,all_dit_call_counts=call_log,timestep=250,history_frames=0,
                   output_resolution=list(prediction.shape),frozen_unchanged=True,
                   checkpoint_roundtrip_max_error=float((prediction-reloaded).abs().max()),
                   disabled_max_error=float((original-disabled).abs().max()),
                   peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)
    trace.close()
    save_json(ROOT/'audit/check.json',receipt)
    print(json.dumps({'passed':True,'receipt':str(ROOT/'audit/check.json')}),flush=True)


if __name__ == '__main__':
    main()
