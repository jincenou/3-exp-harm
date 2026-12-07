"""Interleaved inference timing on one GPU, using frozen final models."""
import json
import random
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from common import ROOT, build, save_json
from data import Pairs
from experts import load_adapter
from provenance import locked, sha, validate_checkpoint


def processes(uuid):
    result = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
         '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    rows = [line.split(',') for line in result.stdout.splitlines() if line.strip()]
    return [dict(gpu_uuid=parts[0].strip(), pid=int(parts[1]), used_mib=parts[2].strip())
            for parts in rows if parts[0].strip().removeprefix('GPU-') == uuid]


def main():
    out = ROOT / 'results/benchmark'
    out.mkdir(exist_ok=False)
    identity = locked(ROOT)
    torch.set_num_threads(4)
    dataset = Pairs(ROOT / 'audit/val.jsonl')
    # Four evenly spaced, pre-specified records per validation scene, no score selection.
    chosen = []
    for scene in sorted({row['scene'] for row in dataset.rows}):
        indexes = [i for i, row in enumerate(dataset.rows) if row['scene'] == scene]
        chosen.extend(indexes[int(position)] for position in np.linspace(0, len(indexes)-1, 4))
    inputs = [(dataset.rows[i]['exposure_id'], dataset[i]['source'][None].cuda().to(torch.bfloat16))
              for i in chosen]
    uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    models, counters, hashes = {}, {}, {}
    for method in ('B0', 'B1', 'B2', 'B3'):
        model, _ = build(method)
        if method != 'B0':
            path = ROOT / 'runs' / method / 'final.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            validate_checkpoint(ROOT, checkpoint, method)
            load_adapter(model, checkpoint['adapter'])
            hashes[method] = sha(path)
        else:
            hashes[method] = None
        model.requires_grad_(False).eval()
        counters[method] = [0]
        def count(*args, counter=counters[method]):
            counter[0] += 1
        model.unet.dit.register_forward_hook(count)
        models[method] = model

    records, snapshots = [], []
    rng = random.Random(42)
    resident = torch.cuda.memory_allocated()
    with torch.inference_mode():
        for model in models.values():
            for _ in range(5):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    model(inputs[0][1])
        for round_number in range(3):
            for sample_id, source in inputs:
                active = processes(uuid)
                snapshots.append(dict(round=round_number, id=sample_id, processes=active))
                if len(active) != 1:
                    raise RuntimeError(f'Controlled timing requires one compute process on GPU {uuid}: {active}')
                order = list(models)
                rng.shuffle(order)
                for method in order:
                    torch.cuda.synchronize()
                    counters[method][0] = 0
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        pred = models[method](source)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter()-started
                    assert counters[method][0] == 1 and torch.isfinite(pred).all()
                    records.append(dict(method=method, id=sample_id, round=round_number,
                                        seconds=seconds, dit_calls=1,
                                        total_peak_allocated=torch.cuda.max_memory_allocated()))
                    del pred
            print(json.dumps(dict(stage='timing', round=round_number+1, records=len(records))), flush=True)
        # Repeatability is an engineering diagnostic, not an additional quality score.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            first = models['B3'](inputs[0][1])
            second = models['B3'](inputs[0][1])
        repeat_error = float((first.float()-second.float()).abs().max())

    ending = processes(uuid)
    if len(ending) != 1:
        raise RuntimeError(f'External GPU job appeared before benchmark completion: {ending}')
    summaries = {}
    for method in models:
        durations = [row['seconds'] for row in records if row['method'] == method]
        summaries[method] = dict(calls=len(durations), median_seconds=statistics.median(durations),
                                 p95_seconds=float(np.percentile(durations, 95)),
                                 mean_seconds=statistics.mean(durations))
    save_json(out / 'records.json', records)
    save_json(out / 'processes.json', snapshots+[dict(stage='end', processes=ending)])
    save_json(out / 'summary.json', dict(status='passed', gpu_uuid=uuid,
        gpu_name=torch.cuda.get_device_name(0), resolution=[576, 1024], precision='BF16', batch=1,
        history_frames=0, timestep=250, diffusion_forward_calls=1,
        protocol='Four frozen models resident, randomized interleaved order on identical 16 validation inputs, three rounds, five warmups per method',
        timing='VAE encode + one DiT + VAE decode, synchronized wall time; excludes disk, metrics and process queries',
        memory_scope='All four models and 16 input tensors are resident; not a standalone per-model memory benchmark',
        resident_allocated_bytes=resident, checkpoint_sha256=hashes,
        config_sha256=identity['config_sha256'], manifest_sha256=identity['manifest_sha256']['val'],
        source_sha256=sha(Path(__file__)), b3_repeat_max_abs=repeat_error,
        external_gpu_compute_processes_detected=False, methods=summaries))
    print(json.dumps(dict(status='passed', methods=summaries, repeat_max_abs=repeat_error)), flush=True)


if __name__ == '__main__':
    main()
