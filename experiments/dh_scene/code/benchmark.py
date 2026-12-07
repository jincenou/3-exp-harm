"""Isolated-GPU, matched-input latency benchmark for frozen scene experts.

No quality network is loaded. Method blocks rotate across rounds; each block
loads only the requested model and condition encoder, warms up identically,
then measures the same fixed validation inputs. Model loading and restoration
input decoding/transfer are excluded; live routing input decoding is included.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('/mnt/ojc/workplace2/dh_scene')
METHOD_KEYS = ('config_sha256', 'checkpoint_sha256', 'bank_sha256', 'router_sha256',
               'assignments_sha256', 'mode', 'expert', 'evaluator_sha256', 'implementation_sha256')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def select_inputs(rows, maximum=20):
    """At most two per scene: median edited and median unedited, without scores."""
    scenes = sorted({row['scene'] for row in rows})
    if len(scenes) > maximum:
        raise ValueError('The declared sample cap cannot cover every validation scene')
    first, second = [], []
    for scene in scenes:
        candidates = sorted((r for r in rows if r['scene'] == scene),
                            key=lambda row: (row.get('timestamp_us', 0), row['pair_id']))
        edited = [r for r in candidates if r['edited']]
        unedited = [r for r in candidates if not r['edited']]
        primary = edited if edited else unedited
        first.append(primary[len(primary) // 2])
        if edited and unedited:
            second.append(unedited[len(unedited) // 2])
    selected = first + second[:maximum - len(first)]
    if len({r['pair_id'] for r in selected}) != len(selected):
        raise ValueError('Timing input IDs are not unique')
    return selected


def rotated_order(labels, round_index):
    if not labels or len(set(labels)) != len(labels):
        raise ValueError('Timing method names must be nonempty and unique')
    shift = round_index % len(labels)
    return labels[shift:] + labels[:shift]


def validate_method(identity, frozen, config_path, evaluator_path=None):
    keys = METHOD_KEYS + (('image_protocol_sha256',) if 'image_protocol_sha256' in frozen else ())
    if {key: identity[key] for key in keys} != frozen:
        raise ValueError('Benchmark method differs from the frozen method family')
    if identity['config_sha256'] != sha(config_path):
        raise ValueError('Benchmark configuration changed')
    if identity['evaluator_sha256'] != sha(evaluator_path or ROOT / 'code/evaluate.py'):
        raise ValueError('Benchmark references an unaudited evaluation implementation')
    if identity.get('image_protocol_sha256') and sha(identity['image_protocol_path']) != identity['image_protocol_sha256']:
        raise ValueError('Benchmark image-export identity changed')
    for name, expected in identity['implementation_sha256'].items():
        if sha(ROOT / 'code' / name) != expected:
            raise ValueError(f'Changed implementation: {name}')
    for key in ('checkpoint', 'router', 'assignments'):
        path = identity.get(key + '_path')
        expected = identity.get(key + '_sha256')
        if bool(path) != bool(expected) or (path and sha(path) != expected):
            raise ValueError(f'Changed or missing source for {key}')
    bank_paths = identity.get('bank_paths')
    if bool(bank_paths) != bool(identity.get('bank_sha256')):
        raise ValueError('Expert-bank paths/hashes incomplete')
    if bank_paths and [sha(path) for path in bank_paths] != identity['bank_sha256']:
        raise ValueError('Expert-bank checkpoint changed')
    if identity['mode'] in ('routed', 'permuted') and not identity.get('router_path'):
        raise ValueError('Live routing needs a frozen condition encoder and centers')


def gpu_processes(uuid):
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
                            check=True, text=True, capture_output=True)
    processes = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields = [value.strip() for value in line.split(',')]
        if len(fields) != 2:
            raise ValueError('Unrecognized GPU process query output')
        if fields[0] == uuid:
            processes.append(int(fields[1]))
    if len(processes) != 1:
        raise RuntimeError(f'Benchmark requires exactly its own live compute process on {uuid}; observed {processes}')
    return processes


def parameter_counts(model, modules, router, mode, bank_count):
    per_adapter = sum(module.a.numel() + module.b.numel() for module in modules.values())
    base_count = sum(p.numel() for p in model.parameters()) - per_adapter
    bank_elements = sum(module.bank_a.numel() + module.bank_b.numel()
                        for module in modules.values() if module.bank_a is not None)
    total_lora = bank_elements if bank_count else per_adapter
    active_lora = total_lora if mode == 'mean' else per_adapter
    condition_total, condition_active = 0, 0
    if router and router.extractor is not None:
        condition_total = sum(p.numel() for p in router.extractor.model.parameters())
        condition_active = sum(p.numel() for p in router.extractor.model.visual_control.parameters())
    return {'frozen_harmonizer_vae_parameters': base_count,
            'total_expert_lora_parameters': total_lora,
            'active_lora_parameters': active_lora,
            'resident_lora_elements': per_adapter + bank_elements,
            'unused_template_lora_elements_when_bank_loaded': per_adapter if bank_count else 0,
            'condition_encoder_total_parameters': condition_total,
            'condition_encoder_active_branch_parameters': condition_active,
            'total_resident_model_and_encoder_elements': base_count + per_adapter + bank_elements + condition_total,
            'count_note': 'Bank tensors are registered buffers; count them explicitly. The current wrapper retains an unused template adapter when a bank is loaded.'}


def measure_block(cfg, identity, selected, input_cache, rounds_index, warmup, gpu_uuid):
    import torch
    from adapters import load_adapter, load_bank, set_route
    from model import build
    from routing import ImageRouter

    checkpoint_path = identity.get('checkpoint_path')
    bank_paths = identity.get('bank_paths')
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False) if checkpoint_path else None
    bank = [torch.load(path, map_location='cpu', weights_only=False) for path in bank_paths] if bank_paths else None
    rank = state['identity']['rank'] if state else bank[0]['identity']['rank'] if bank else cfg['rank']
    model, modules = build(cfg, rank=rank, with_adapter=bool(state or bank))
    if state:
        if state['identity']['config_sha256'] != identity['config_sha256']:
            raise ValueError('Adapter configuration mismatch')
        load_adapter(model, state['adapter'])
    if bank:
        if any(item['identity']['config_sha256'] != identity['config_sha256'] for item in bank):
            raise ValueError('Bank configuration mismatch')
        if len({item['identity']['init_sha256'] for item in bank}) != 1:
            raise ValueError('Bank does not share one adaptation origin')
        load_bank(model, [item['adapter'] for item in bank])
        if identity['mode'] == 'mean':
            set_route(model, weights=[1 / len(bank)] * len(bank))
        else:
            set_route(model, index=identity['expert'])
    model.eval().requires_grad_(False)
    router = ImageRouter(identity['router_path'], model, len(bank), permuted=identity['mode'] == 'permuted') if identity['mode'] in ('routed', 'permuted') else None
    counts = parameter_counts(model, modules, router, identity['mode'], len(bank) if bank else 0)
    calls = [0]
    def count_calls(*unused):
        calls[0] += 1
    handle = model.unet.dit.register_forward_hook(count_calls)
    records = []
    with torch.inference_mode():
        source = input_cache[selected[0]['pair_id']].cuda().to(torch.bfloat16)
        for _ in range(warmup):
            calls[0] = 0
            if router:
                router.prepare(selected[0]['input'])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = model(source)
            if calls[0] != 1 or not torch.isfinite(prediction).all():
                raise RuntimeError('Warmup violated finite one-DiT operation')
        torch.cuda.synchronize()
        del source, prediction
        process_before = gpu_processes(gpu_uuid)
        for row in selected:
            source = input_cache[row['pair_id']].cuda().to(torch.bfloat16)
            calls[0] = 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            if router:
                router.prepare(row['input'])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = model(source)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated()
            if calls[0] != 1 or not torch.isfinite(prediction).all():
                raise RuntimeError('Timed prediction violated finite one-DiT operation')
            records.append({'method': identity['label'], 'round': rounds_index,
                'pair_id': row['pair_id'], 'scene': row['scene'], 'log': row['log'],
                'seconds': elapsed, 'peak_gpu_bytes': peak, 'dit_calls': calls[0],
                'selected_expert': router.last_index if router else None})
            del source, prediction
        process_after = gpu_processes(gpu_uuid)
    handle.remove()
    if router:
        router.close()
    return records, {'parameters': counts, 'gpu_processes_before': process_before,
                     'gpu_processes_after': process_after,
                     'warmup': warmup, 'input_ids': [r['pair_id'] for r in selected]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', type=Path, required=True)
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--identity-split', choices=('val', 'test'), default='test')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/base.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/val.jsonl')
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--maximum-inputs', type=int, default=20)
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/benchmark/final')
    args = parser.parse_args()
    if args.rounds < len(args.labels) or args.warmup < 3 or not 1 <= args.maximum_inputs <= 20:
        raise ValueError('Require a complete rotating method cycle, at least three warmups, and at most twenty inputs')
    rotated_order(args.labels, 0)
    cfg = json.loads(args.config.read_text())
    family = json.loads(args.family.read_text())
    if family.get('status') != 'passed' or family.get('method_family_locked') is not True:
        raise ValueError('Benchmark requires the completed frozen method family')
    receipt = json.loads((ROOT / 'audit/data_receipt.json').read_text())
    if receipt['status'] != 'passed' or receipt['manifests']['val']['sha256'] != sha(args.manifest):
        raise ValueError('Benchmark uses only the complete frozen validation pool for input selection')
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    selected = select_inputs(rows, args.maximum_inputs)
    identities = {}
    for label in args.labels:
        path = ROOT / 'runs/evaluation' / args.identity_split / label / 'shard_00/identity.json'
        identities[label] = json.loads(path.read_text())
        evaluator = Path(family['test_evaluator_path']) if args.identity_split == 'test' and family.get('test_evaluator_path') else ROOT / 'code/evaluate.py'
        if args.identity_split == 'test' and family.get('test_evaluator_sha256') != sha(evaluator):
            raise ValueError('Frozen test evaluator provenance changed')
        validate_method(identities[label], family['methods'][label], args.config, evaluator)
        status = json.loads(path.with_name('status.json').read_text())
        if status['status'] != 'complete':
            raise ValueError('A benchmarked method must already have completed evaluation')
    import torch
    from model import Pairs
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one idle GPU to the benchmark process')
    properties = torch.cuda.get_device_properties(0)
    gpu_uuid = str(properties.uuid)
    # Create our context before the exclusivity query; host PID differs in Docker.
    context = torch.empty(1, device='cuda')
    gpu_processes(gpu_uuid)
    del context
    identity = {'benchmark_sha256': sha(__file__), 'family_sha256': sha(args.family),
                'config_sha256': sha(args.config), 'manifest_sha256': sha(args.manifest),
                'selected_ids': [r['pair_id'] for r in selected], 'labels': args.labels,
                'rounds': args.rounds, 'warmup': args.warmup,
                'method_identities': identities,
                'gpu_uuid': gpu_uuid, 'gpu_name': properties.name,
                'gpu_total_bytes': properties.total_memory, 'torch': torch.__version__,
                'cuda': torch.version.cuda,
                'timing_scope': 'VAE encode/decode + one DiT + live condition feature extraction and centroid choice; excludes weight loading, restoration input decoding and CPU-to-GPU transfer, metrics and output saving. Condition encoder image decoding is included as in deployed routing.',
                'schedule': 'Rotate complete method blocks across rounds; same fixed inputs and warmup count. Only one method/condition encoder resident per block; no LPIPS or SSIM network loaded.'}
    identity_path = args.out / 'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Existing benchmark identity differs; do not mix runs')
    save_json(identity_path, identity)
    input_cache = {r['pair_id']: Pairs.image(r['input'])[None, :, None] for r in selected}
    all_records, block_receipts = [], []
    for round_index in range(args.rounds):
        for label in rotated_order(args.labels, round_index):
            block_path = args.out / 'blocks' / f'{round_index:02d}_{label}.json'
            if block_path.exists():
                block = json.loads(block_path.read_text())
                if block['identity_sha256'] != sha(identity_path):
                    raise ValueError('Timing block belongs to a different benchmark')
            else:
                gc.collect()
                torch.cuda.empty_cache()
                observed, block_receipt = measure_block(cfg, identities[label], selected, input_cache,
                                                       round_index, args.warmup, gpu_uuid)
                block = {'identity_sha256': sha(identity_path), 'records': observed,
                         'receipt': block_receipt}
                save_json(block_path, block)
                gc.collect()
                torch.cuda.empty_cache()
            if {r['pair_id'] for r in block['records']} != set(identity['selected_ids']) or len(block['records']) != len(selected):
                raise ValueError('Timing block input coverage differs')
            if any(r['round'] != round_index or r['method'] != label or r['dit_calls'] != 1 for r in block['records']):
                raise ValueError('Timing block scope differs')
            all_records.extend(block['records'])
            block_receipts.append({'round': round_index, 'method': label, **block['receipt']})
            save_json(args.out / 'status.json', {'status': 'running', 'pid': os.getpid(),
                'completed_blocks': len(block_receipts), 'total_blocks': args.rounds * len(args.labels)})
            print(json.dumps({'method': label, 'round': round_index, 'completed_blocks': len(block_receipts)}), flush=True)
    output = {}
    for label in args.labels:
        measured = [r for r in all_records if r['method'] == label]
        seconds = [r['seconds'] for r in measured]
        counts = [r['parameters'] for r in block_receipts if r['method'] == label]
        if any(item != counts[0] for item in counts):
            raise ValueError('Parameter accounting changed between timing rounds')
        output[label] = {'timed_predictions': len(measured), 'distinct_inputs': len(selected),
            'median_seconds': float(np.median(seconds)), 'p95_seconds': float(np.percentile(seconds, 95)),
            'mean_seconds': float(np.mean(seconds)), 'peak_gpu_bytes': max(r['peak_gpu_bytes'] for r in measured),
            **counts[0]}
    with (args.out / 'records.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_records[0]))
        writer.writeheader()
        writer.writerows(all_records)
    save_json(args.out / 'summary.json', {'status': 'passed', 'identity_sha256': sha(identity_path),
        'methods': output, 'blocks': block_receipts,
        'quality_scores': 'Not computed in timing process; use the full paired evaluation.',
        'memory_scope': 'Actual process CUDA allocated peak with only the method and its required condition encoder resident. No perceptual metric network is loaded.',
        'exclusivity_scope': 'NVML compute-process query before/after every measured block; only this benchmark context is allowed.'})
    save_json(args.out / 'status.json', {'status': 'complete', 'pid': os.getpid(),
        'completed_blocks': len(block_receipts), 'total_blocks': args.rounds * len(args.labels)})
    print(json.dumps({'status': 'passed', 'output': str(args.out), 'methods': output}), flush=True)


if __name__ == '__main__':
    main()
