"""Real-model engineering validation on training images, never formal weights."""
import argparse
import json
import time
from pathlib import Path
import lpips
import torch
from adapters import (LowRank, adapter_state, load_adapter, expand_state, load_bank,
                      set_route, enable_adapters)
from model import ROOT, Pairs, build, frozen_hash, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default=str(ROOT / 'data/train.jsonl'))
    parser.add_argument('--config', default=str(ROOT / 'configs/base.json'))
    parser.add_argument('--output', default=str(ROOT / 'audit/smoke.json'))
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    torch.set_num_threads(4)
    model, modules = build(cfg)
    model.eval()
    sample = Pairs(args.manifest)[0]
    x = sample['source'][None].cuda().to(torch.bfloat16)
    target = sample['target'][None].cuda()
    metric = lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    initial = adapter_state(model)
    frozen = frozen_hash(model)
    calls = [0]
    hook = model.unet.dit.register_forward_hook(lambda *unused: calls.__setitem__(0, calls[0] + 1))
    features = []
    feature_hook = modules['unet.dit.blocks.4.mlp.layer2'].register_forward_pre_hook(
        lambda unused, inputs: features.append(torch.cat((inputs[0].float().mean(dim=(1, 2, 3)),
                                                         inputs[0].float().std(dim=(1, 2, 3), correction=0)), -1).detach().cpu()))

    def predict():
        calls[0] = 0
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(x).squeeze(2)
        if calls[0] != 1:
            raise AssertionError('A prediction must use one DiT call')
        return output

    with torch.no_grad():
        enable_adapters(model, False)
        baseline = predict()
        repeated = predict()
        enable_adapters(model, True)
        zero = predict()
        if not torch.equal(baseline, zero) or not torch.equal(baseline, repeated):
            raise AssertionError('Zero adapter or repeated baseline mismatch')
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['learning_rate'], betas=cfg['betas'], weight_decay=cfg['weight_decay'])
    events = []
    for update in range(2):
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        output = predict()
        mse = torch.nn.functional.mse_loss(output.float(), target.float())
        perceptual = metric(output.float(), target.float()).clamp(0, .3).mean()
        loss = mse + .3 * perceptual
        loss.backward()
        gradients = {name: float(p.grad.float().norm()) for name, p in model.named_parameters() if p.requires_grad}
        if not all(torch.isfinite(p.grad).all() for p in parameters):
            raise AssertionError('Nonfinite gradient')
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        event = {'step': update + 1, 'loss': float(loss), 'mse': float(mse), 'clamped_lpips': float(perceptual),
                 'grad_norm': float(norm), 'a_grad_sum': sum(v for n, v in gradients.items() if n.endswith('.a')),
                 'b_grad_sum': sum(v for n, v in gradients.items() if n.endswith('.b')),
                 'seconds': time.monotonic() - tick,
                 'peak_memory_gb': torch.cuda.max_memory_allocated() / 1e9}
        events.append(event)
        print(json.dumps(event), flush=True)
    trained = adapter_state(model)
    if events[0]['a_grad_sum'] != 0 or events[0]['b_grad_sum'] <= 0 or events[1]['a_grad_sum'] <= 0:
        raise AssertionError('Expected LoRA factor gradients were not observed')
    if not any(not torch.equal(v, initial[name]) for name, v in trained.items()):
        raise AssertionError('Adapter did not update')
    if frozen_hash(model) != frozen:
        raise AssertionError('Backbone changed')
    checkpoint = ROOT / 'audit/smoke_adapter.pt'
    torch.save({'adapter': trained, 'engineering_only': True}, checkpoint)
    with torch.no_grad():
        prediction = predict()
        enable_adapters(model, False)
        disabled = predict()
        enable_adapters(model, True)
        load_adapter(model, initial)
        load_adapter(model, torch.load(checkpoint, weights_only=True)['adapter'])
        reloaded = predict()
        if not torch.equal(disabled, baseline) or not torch.equal(prediction, reloaded):
            raise AssertionError('Disabling or reloading did not reproduce the reference')
        load_bank(model, [trained, trained])
        set_route(model, index=0)
        top1 = predict()
        set_route(model, index=1)
        second = predict()
        set_route(model, weights=[.5, .5])
        mixture = predict()
        if not torch.equal(top1, prediction) or not torch.equal(second, prediction):
            raise AssertionError('Whole-image expert selection changed identical experts')
        mixture_max_error = float((mixture - prediction).abs().max())
        mixture_mean_error = float((mixture - prediction).abs().mean())
        if mixture_max_error > .02 or mixture_mean_error > .001:
            raise AssertionError('Equal-expert mixture differs beyond BF16 numerical tolerance')
    # Validate the exact FP32 low-rank formula separately from BF16 full-image arithmetic.
    expanded = expand_state(trained, 16, cfg['lora_alpha'], cfg['lora_alpha'])
    algebra_errors = {}
    for name in sorted(k[:-2] for k in trained if k.endswith('.a')):
        h = torch.randn(16, trained[name + '.a'].shape[1], generator=torch.Generator().manual_seed(17))
        old = torch.nn.functional.linear(torch.nn.functional.linear(h, trained[name + '.a']), trained[name + '.b'])
        new = torch.nn.functional.linear(torch.nn.functional.linear(h, expanded[name + '.a']), expanded[name + '.b']) * .5
        error = float((old - new).abs().max())
        if not torch.allclose(old, new, atol=1e-6, rtol=1e-5):
            raise AssertionError('Function-equivalent expansion failed')
        algebra_errors[name] = error
    # The pre-first-adapter feature must be independent of later adapter choices.
    feature_error = max(float((value - features[0]).abs().max()) for value in features)
    if feature_error != 0:
        raise AssertionError('Pre-adapter routing feature depends on the adapter')
    hook.remove()
    feature_hook.remove()
    save_json(args.output, {'status': 'passed', 'engineering_only': True, 'sample_id': sample['pair_id'],
              'manifest': args.manifest, 'input_shape': list(x.shape), 'target_shape': list(target.shape),
              'trainable_count': sum(p.numel() for p in parameters), 'frozen_sha256': frozen,
              'baseline_repeat_max_error': float((baseline - repeated).abs().max()),
              'zero_adapter_max_error': float((baseline - zero).abs().max()),
              'disabled_max_error': float((baseline - disabled).abs().max()),
              'reload_max_error': float((prediction - reloaded).abs().max()),
              'top1_identical_expert_max_error': float((top1 - second).abs().max()),
              'equal_mixture_max_error': mixture_max_error, 'equal_mixture_mean_error': mixture_mean_error,
              'rank_expansion_fp32_max_errors': algebra_errors, 'pre_adapter_feature_max_error': feature_error,
              'single_dit_call_per_prediction': True, 'decoder_gradient_path_verified': True,
              'events': events})


if __name__ == '__main__':
    main()
