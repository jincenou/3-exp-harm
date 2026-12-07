"""Compare real image-only online routing with persisted offline features."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import torch
from adapters import load_bank
from model import ROOT, Pairs, build, sha, save_json
from routing import ImageRouter


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--router', default=str(ROOT / 'features/selection/router.json'))
    parser.add_argument('--witness', default=str(ROOT / 'data/route_witness.jsonl'))
    parser.add_argument('--boundary', default=str(ROOT / 'data/route_boundary_witness.jsonl'))
    parser.add_argument('--features')
    parser.add_argument('--extra-boundary')
    args = parser.parse_args()
    metadata_path = Path(args.router)
    metadata = json.loads(metadata_path.read_text())
    primary, boundary = rows(args.witness), rows(args.boundary)
    assert len(primary) == 64 and Counter(r['engineering_split'] for r in primary) == {'train': 32, 'val': 32}
    assert len(boundary) == 16 and Counter(r['engineering_split'] for r in boundary) == {'train': 8, 'val': 8}
    extra_boundary = rows(args.extra_boundary) if args.extra_boundary else []
    selected = {r['pair_id']: r for r in primary + boundary + extra_boundary}
    assignment = {r['pair_id']: r['group'] for r in rows(metadata_path.parent / 'assignments.jsonl')}
    offline = {}
    feature_directory = Path(args.features or metadata.get('source_feature_directory', str(ROOT / 'features' / metadata['backend'])))
    for file in sorted(feature_directory.glob('shard_*/chunk_*.npz')):
        with np.load(file, allow_pickle=False) as chunk:
            ids = chunk['ids'].tolist()
            matches = [(i, key) for i, key in enumerate(ids) if key in selected]
            if matches:
                vectors = chunk['features']
                for i, key in matches:
                    if key in offline:
                        raise ValueError('Duplicate offline witness')
                    offline[key] = vectors[i].copy()
    if set(offline) != set(selected):
        raise ValueError('Missing persisted offline features for witness inputs')
    with np.load(metadata_path.with_suffix('.npz'), allow_pickle=False) as arrays:
        mean, scale, components, centers = [arrays[k] for k in ('mean', 'scale', 'components', 'centers')]
    torch.set_num_threads(4)
    model, modules = build()
    state = torch.load(ROOT / 'runs/engineering_dist/final.pt', map_location='cpu', weights_only=False)['adapter']
    load_bank(model, [state] * metadata['k'])
    model.eval().requires_grad_(False)
    router = ImageRouter(metadata_path, model, metadata['k'])
    live_layouts = set()
    layout_hook = None
    if metadata['backend'] == 'daclip':
        def inspect_layout(module, arguments):
            images = arguments[0]
            if not images.is_contiguous():
                raise AssertionError('Canonical DA-CLIP live input must be contiguous NCHW')
            live_layouts.add(tuple(images.stride()))
        layout_hook = router.extractor.model.visual_control.register_forward_pre_hook(inspect_layout)
    call_count = [0]
    hook = model.unet.dit.register_forward_hook(lambda *unused: call_count.__setitem__(0, call_count[0] + 1))
    observed = {}
    started = time.monotonic()
    with torch.inference_mode():
        for key, row in selected.items():
            # No target image, target path, mask or GT score is consumed by this check.
            image = Pairs.image(row['input'])[None, :, None].cuda().to(torch.bfloat16)
            router.prepare(row['input'])
            call_count[0] = 0
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = model(image)
            if call_count[0] != 1 or not torch.isfinite(prediction).all():
                raise AssertionError('Live routing must preserve one finite DiT prediction')
            live = router.last_features[0].float().cpu().numpy()
            reference = offline[key]
            difference = live - reference
            cosine = float(np.dot(live, reference) / (np.linalg.norm(live) * np.linalg.norm(reference)))
            reference_projected = ((reference - mean) / scale) @ components.T
            live_cpu_projected = ((live - mean) / scale) @ components.T
            with torch.autocast('cuda', enabled=False):
                live_gpu_projected = (((router.last_features - router.mean) / router.scale) @ router.components.T)[0].cpu().numpy()
            reference_distance = ((reference_projected[None] - centers) ** 2).sum(1)
            live_cpu_distance = ((live_cpu_projected[None] - centers) ** 2).sum(1)
            offline_group = int(assignment[key])
            cpu_group = int(live_cpu_distance.argmin())
            selected_group = int(router.last_condition)
            if int(reference_distance.argmin()) != offline_group:
                raise AssertionError('Persisted assignment disagrees with frozen centers')
            observed[key] = {'pair_id': key, 'split': row['engineering_split'], 'scene': row['scene'], 'log': row['log'],
                             'offline_group': offline_group, 'online_group': selected_group,
                             'live_feature_cpu_group': cpu_group,
                             'route_agrees': selected_group == offline_group,
                             'feature_max_abs': float(np.abs(difference).max()),
                             'feature_rms': float(np.sqrt(np.mean(difference ** 2))), 'feature_cosine': cosine,
                             'projection_cpu_gpu_max_abs': float(np.abs(live_cpu_projected - live_gpu_projected).max()),
                             'projection_offline_online_max_abs': float(np.abs(reference_projected - live_gpu_projected).max()),
                             'offline_margin_squared_distance': float(np.sort(reference_distance)[1] - np.sort(reference_distance)[0]),
                             'dit_calls': call_count[0], 'expert_shared_all_four_layers':
                                 all(m.active_index == router.last_index for m in modules.values())}
    router.close()
    hook.remove()
    if layout_hook is not None:
        layout_hook.remove()

    def summarize(members):
        result = [observed[row['pair_id']] for row in members]
        return {'count': len(result), 'ids': [r['pair_id'] for r in result],
                'split_counts': dict(Counter(r['split'] for r in result)),
                'agreement_count': sum(r['route_agrees'] for r in result),
                'agreement_fraction': sum(r['route_agrees'] for r in result) / len(result),
                'feature_max_abs': max(r['feature_max_abs'] for r in result),
                'feature_rms_max': max(r['feature_rms'] for r in result),
                'feature_cosine_min': min(r['feature_cosine'] for r in result),
                'projection_cpu_gpu_max_abs': max(r['projection_cpu_gpu_max_abs'] for r in result),
                'projection_offline_online_max_abs': max(r['projection_offline_online_max_abs'] for r in result),
                'mismatches': [r for r in result if not r['route_agrees']]}
    main_result, boundary_result = summarize(primary), summarize(boundary)
    extra_result = summarize(extra_boundary) if extra_boundary else None
    passed = all(r['route_agrees'] and r['live_feature_cpu_group'] == r['online_group']
                 and r['expert_shared_all_four_layers'] and r['feature_cosine'] >= .999 for r in observed.values())
    receipt = {'status': 'passed' if passed else 'failed', 'backend': metadata['backend'], 'k': metadata['k'],
               'router_json_sha256': sha(metadata_path), 'router_npz_sha256': sha(metadata_path.with_suffix('.npz')),
               'primary_witness_sha256': sha(args.witness), 'boundary_witness_sha256': sha(args.boundary),
               'primary': main_result, 'boundary': boundary_result, 'extra_boundary': extra_result,
               'offline_precision': 'FP16 DA-CLIP autocast, FP32 pooling and CPU projection',
               'online_precision': 'FP16 DA-CLIP autocast, FP32 pooling and GPU projection; BF16 Harmonizer',
               'offline_image_batch': metadata['source_receipts'][0].get('image_batch', 16), 'online_image_batch': 1,
               'feature_directory': str(feature_directory),
               'live_input_tensor_strides': sorted(live_layouts),
               'unique_predictions': len(observed),
               'one_dit_per_input': True, 'target_or_mask_consumed': False, 'test_inputs_consumed': False,
               'feature_cosine_acceptance_min': .999, 'required_route_agreement': 1.0,
               'seconds': time.monotonic() - started, 'records': list(observed.values())}
    save_json(ROOT / 'audit/features_online_check.json', receipt)
    print(json.dumps({k: receipt[k] for k in ('status', 'backend', 'k', 'primary', 'boundary', 'seconds')}), flush=True)
    if not passed:
        raise AssertionError('Online/offline routing witness failed; inspect saved mismatches')


if __name__ == '__main__':
    main()
