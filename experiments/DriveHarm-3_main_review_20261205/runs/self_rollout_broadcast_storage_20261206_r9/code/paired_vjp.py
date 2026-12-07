"""Diagnose saved-tensor storage independently of a stochastic loss backward.

This is an isolated chain-rule diagnostic at 512x288, not formal training or
proof that a different-resolution distributed training run is equivalent.
Reference tensor snapshots exist only in host RAM; no checkpoint is emitted.
"""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path

OLD = Path('/mnt/ojc/workplace2/dh_history_rollout/b_experiment')
sys.path.insert(0, str(OLD / 'code'))
import torch
import torch.nn.functional as F
import lpips
from b_model import build, rgb_tensor, self_history, sha, save_json
from opticalflow_loss import TorchvisionRAFT, CharbonnierLoss, get_temporal_loss
from broadcast_storage import BroadcastPreservingSaveOnCPU


def clone(t):
    return t.detach().cpu().clone()


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(named, reference):
    n = mismatched = missing = numel = 0
    ss_ref = ss_cur = ss_diff = dot = max_abs = 0.0
    worst = []
    for name, value in named:
        ref = reference.get(name)
        n += 1
        if value is None or ref is None:
            missing += int((value is None) != (ref is None))
            continue
        cur = value.detach().cpu()
        if cur.shape != ref.shape or cur.dtype != ref.dtype:
            raise RuntimeError(f'Tensor contract changed: {name}')
        exact = torch.equal(cur, ref)
        mismatched += int(not exact)
        numel += cur.numel()
        a = cur.float().reshape(-1)
        b = ref.float().reshape(-1)
        diff = a - b
        local = float(diff.abs().max()) if diff.numel() else 0.0
        max_abs = max(max_abs, local)
        ss_ref += float((b * b).sum(dtype=torch.float64))
        ss_cur += float((a * a).sum(dtype=torch.float64))
        ss_diff += float((diff * diff).sum(dtype=torch.float64))
        dot += float((a * b).sum(dtype=torch.float64))
        if not exact:
            worst.append((local, name))
    cosine = dot / math.sqrt(ss_ref * ss_cur) if ss_ref and ss_cur else None
    return {'tensors': n, 'elements': numel, 'mismatched_tensors': mismatched,
            'missing_gradient_mismatches': missing, 'exact': mismatched == 0 and missing == 0,
            'max_abs': max_abs, 'l2_difference': math.sqrt(ss_diff),
            'relative_l2': math.sqrt(ss_diff / ss_ref) if ss_ref else None,
            'cosine': cosine, 'worst_by_absolute_error': sorted(worst, reverse=True)[:5]}


def parameter_snapshot(named, grads=False):
    return {n: None if (p.grad if grads else p) is None else clone(p.grad if grads else p)
            for n, p in named}


def state_items(optimizer, named):
    return [(n + '/' + k, v) for n, p in named
            for k, v in optimizer.state.get(p, {}).items() if torch.is_tensor(v)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', choices=['B1', 'B2'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reserve-gib', type=float, default=0.)
    parser.add_argument('--memory-cap-gib', type=float, default=36.)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((OLD / 'configs/full_compute_candidate.json').read_text())
    cfg['size'] = [512, 288]
    torch.cuda.set_device(0)
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(args.memory_cap_gib * 2**30 / total_memory)
    if args.reserve_gib:
        # Keep allocator space reserved between variants so external memory-aware
        # queues do not mistake a brief release for a newly available GPU.
        # This diagnostic does not measure the offload capacity requirement.
        reservation = torch.empty(int(args.reserve_gib * 2**30), dtype=torch.uint8, device='cuda:0')
        del reservation
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    start = time.monotonic()
    phase = 'initialization'
    completed = []
    compact_storage = BroadcastPreservingSaveOnCPU()
    contract = {'formal_training': False, 'branch': args.branch, 'torch_deterministic_algorithms_enabled': True, 'warn_only': False, 'strict_model_only': True, 'loss_backward_determinism_disabled_to_preserve_original_cuda_warp': True, 'unsupported_model_ops_raise': True, 'size_wh': cfg['size'],
                'full_vae_decode': True, 'history': 4, 'window_length': 9,
                'parameter_dtype': 'float32', 'autocast': 'bfloat16',
                'updates_per_variant': 2, 'accumulation': 2, 'world_size': 1,
                'variants': ['gpu_reference', 'gpu_natural', 'gpu_fixed_vjp',
                             'cpu_natural', 'cpu_fixed_vjp'],
                'loss_backward_split_at_prediction': True,
                'fixed_vjp_uses_real_reference_loss_derivative': True,
                'fixed_vjp_variants_are_attribution_controls_not_training_methods': True,
                'exact_tensor_comparison': 'torch.equal with matching shape and dtype; signed-zero byte identity is not asserted',
                'not_1024_or_DDP_equivalence': True,
                'allocator_reserve_gib': args.reserve_gib,
                'allocator_cap_gib': args.memory_cap_gib,
                'capacity_measurement': False, 'cpu_storage': 'save_on_cpu with zero-stride broadcast axes stored once and expanded on unpack',
                'source_sha256': {str(p): sha(p) for p in [Path(__file__), Path(__file__).with_name('broadcast_storage.py'), OLD / 'code/b_model.py',
                    OLD / 'configs/full_compute_candidate.json', OLD / 'data/windows_W9.jsonl']}}
    save_json(out / 'contract.json', contract)

    def status(state='running'):
        torch.cuda.synchronize()
        data = {'state': state, 'phase': phase, 'elapsed_seconds': time.monotonic() - start,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                'max_host_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                'completed_variants': completed}
        save_json(out / 'status.json', data)
        print(state, phase, round(data['elapsed_seconds'], 1), flush=True)

    try:
        model, audit = build(cfg, device='cuda:0')
        save_json(out / 'initialization.json', audit)
        attention_backends={n:m.backend for n,m in model.named_modules() if hasattr(m,'backend') and n.endswith(('self_attn','cross_attn'))}
        save_json(out / 'attention_backends.json', attention_backends)
        assert attention_backends and all(v=='torch' for v in attention_backends.values())
        named = list(model.named_parameters())
        params = [p for _, p in named if p.requires_grad]
        initial = parameter_snapshot(named)
        buffers = {n: clone(b) for n, b in model.named_buffers()}
        metric = lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
        raft = TorchvisionRAFT(device='cuda:0', use_small=False)
        raft.model.requires_grad_(False).to(dtype=torch.bfloat16)
        temp_loss = CharbonnierLoss(eps=1e-3)
        ledger = [json.loads(l) for l in (OLD / 'data/ledger_temporal_seed20261203_steps2_E8_v2.jsonl').read_text().splitlines()]
        selected = [e for e in ledger if e['history_present']][:4]
        windows = [json.loads(l) for l in (OLD / 'data/windows_W9.jsonl').read_text().splitlines()]
        samples = []
        for e in selected:
            w = windows[e['index']]
            for frame in w['frames']:
                for role in ['input', 'gt']:
                    assert sha(frame['paths'][role]) == frame['file_sha256'][role]
            samples.append((e, w,
                torch.stack([rgb_tensor(f['paths']['input'], tuple(cfg['size'])) for f in w['frames']]),
                torch.stack([rgb_tensor(f['paths']['gt'], tuple(cfg['size'])) for f in w['frames']])))
        save_json(out / 'samples.json', [{'entry': e, 'window_id': w['window_id']} for e, w, _, _ in samples])
        reference_micros = []
        reference_steps = []
        variants = {}

        for variant in contract['variants']:
            phase = variant + '.reset'
            with torch.no_grad():
                for n, p in named:
                    p.copy_(initial[n])
                    p.grad = None
                for n, b in model.named_buffers():
                    b.copy_(buffers[n])
            if hasattr(model._inner_vae(), 'clear_cache'):
                model._inner_vae().clear_cache()
            gc.collect()
            if not args.reserve_gib:
                torch.cuda.empty_cache()
            optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], betas=cfg['betas'],
                eps=cfg['eps'], weight_decay=cfg['weight_decay'], foreach=False)
            use_cpu = variant.startswith('cpu')
            fixed_vjp = variant.endswith('fixed_vjp')
            is_reference = variant == 'gpu_reference'
            steps = []
            torch.cuda.reset_peak_memory_stats()
            status()
            for update in range(2):
                optimizer.zero_grad(set_to_none=True)
                micros = []
                for local_index, (e, w, x, g) in enumerate(samples[update * 2:update * 2 + 2]):
                    micro_index = update * 2 + local_index
                    phase = f'{variant}.update{update+1}.micro{local_index+1}.rollout'
                    status()
                    own = self_history(model, x, int(e['rng_seed']), tuple(cfg['size'])) if args.branch == 'B2' else None
                    refs = own if own is not None else g[-5:-1].flip(0).permute(1, 0, 2, 3)
                    source = torch.cat([x[-1, :, None], refs], 1)[None].cuda().to(torch.bfloat16)
                    target = torch.cat([g[-1, :, None], g[-5:-1].flip(0).permute(1, 0, 2, 3)], 1)[None].cuda()
                    torch.manual_seed(int(e['rng_seed']))
                    storage = compact_storage.context() if use_cpu else contextlib.nullcontext()
                    phase = f'{variant}.update{update+1}.micro{local_index+1}.forward_loss'
                    status()
                    with storage:
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            prediction = model(source)
                        assert prediction.shape == source.shape
                        leaf = prediction.detach().requires_grad_(True)
                        mse = F.mse_loss(leaf[:, :, :1].float(), target[:, :, :1].float())
                        perceptual = metric(leaf[:, :, 0].float(), target[:, :, 0].float()).mean()
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            temporal = get_temporal_loss(leaf.float(), target.float(), raft, temp_loss)
                        loss = mse + cfg['lambda_lpips'] * perceptual.clamp(0, .3) + cfg['lambda_temporal'] * temporal
                        scaled = loss / 2
                    assert torch.isfinite(loss)
                    phase = f'{variant}.update{update+1}.micro{local_index+1}.loss_backward'
                    status()
                    # The original CUDA warp backward is nondeterministic. Keep it
                    # unchanged and isolate its derivative with the fixed-VJP control.
                    # Only this loss derivative runs outside strict model determinism.
                    torch.use_deterministic_algorithms(False)
                    try:
                        actual_incoming = torch.autograd.grad(scaled, leaf)[0]
                    finally:
                        torch.use_deterministic_algorithms(True, warn_only=False)
                    assert torch.isfinite(actual_incoming).all()
                    rec = {'sample_id': w['window_id'], 'output_hash': digest(prediction),
                           'loss': float(loss.detach()), 'mse': float(mse.detach()),
                           'lpips': float(perceptual.detach()), 'temporal': float(temporal.detach()),
                           'computed_incoming_hash': digest(actual_incoming)}
                    if is_reference:
                        reference_micros.append({'output': clone(prediction), 'incoming': clone(actual_incoming),
                                                 'loss': rec['loss']})
                    else:
                        ref = reference_micros[micro_index]
                        rec['output_vs_reference'] = compare([('output', prediction)], {'output': ref['output']})
                        rec['incoming_vs_reference'] = compare([('incoming', actual_incoming)], {'incoming': ref['incoming']})
                        rec['loss_difference'] = rec['loss'] - ref['loss']
                    incoming = reference_micros[micro_index]['incoming'].to(prediction.device) if fixed_vjp else actual_incoming
                    phase = f'{variant}.update{update+1}.micro{local_index+1}.model_backward'
                    status()
                    prediction.backward(incoming)
                    micros.append(rec)
                    del source, target, own, refs, prediction, leaf, mse, perceptual, temporal, loss, scaled, actual_incoming, incoming
                phase = f'{variant}.update{update+1}.optimizer'
                status()
                norm = torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm'], error_if_nonfinite=True)
                gradients = parameter_snapshot(named, grads=True) if is_reference else None
                grad_comparison = None if is_reference else compare([(n, p.grad) for n, p in named], reference_steps[update]['gradients'])
                optimizer.step()
                if is_reference:
                    reference_steps.append({'gradients': gradients, 'parameters': parameter_snapshot(named),
                        'optimizer': {n: clone(v) for n, v in state_items(optimizer, named)}})
                    pc = oc = None
                else:
                    pc = compare(named, reference_steps[update]['parameters'])
                    oc = compare(state_items(optimizer, named), reference_steps[update]['optimizer'])
                steps.append({'step': update + 1, 'micros': micros, 'grad_norm': float(norm),
                              'gradients_vs_reference': grad_comparison, 'parameters_vs_reference': pc,
                              'optimizer_vs_reference': oc})
                save_json(out / f'{variant}.json', {'steps': steps})
            save_json(out / 'storage_summary.json', compact_storage.report())
            variants[variant] = steps
            completed.append(variant)
            del optimizer
            status()
        exact = {}
        for variant in ['gpu_fixed_vjp', 'cpu_fixed_vjp']:
            exact[variant] = all(step['gradients_vs_reference']['exact'] and step['parameters_vs_reference']['exact']
                and step['optimizer_vs_reference']['exact'] and all(m['output_vs_reference']['exact'] for m in step['micros'])
                for step in variants[variant])
        phase = 'complete'
        status('passed')
        save_json(out / 'result.json', {'status': 'passed', 'fixed_vjp_exact_on_tested_steps': exact,
            'elapsed_seconds': time.monotonic() - start, 'contract': contract,
            'formal_training_authorized_by_this_probe': False, 'variants': variants})
    except Exception as exc:
        traceback.print_exc()
        save_json(out / 'result.json', {'status': 'oom' if isinstance(exc, torch.cuda.OutOfMemoryError) else 'failed',
            'phase': phase, 'error': str(exc), 'completed_variants': completed})
        raise


if __name__ == '__main__':
    main()
