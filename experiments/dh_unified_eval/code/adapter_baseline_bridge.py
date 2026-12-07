"""Verify the existing FP32-adapter BF16-autocast context preserves base outputs.

Reuse the frozen history runner's initialization, full VAE/DiT forward, physical
seeds and exact image conversion. The existing adapter modules will be inserted
into the returned predictor's model only after this witness passes.
"""
from argparse import Namespace
import inspect
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from core_metrics import ROOT, save, sha
from run_inference import initialize_model, verify_code_identity

HISTORY = Path('/mnt/ojc/workplace2/dh_history_rollout')
OFFICIAL = Path('/mnt/ojc/workplace2/diffusion_harmonizer/official/src')


def load_base():
    # Cosmos resolves its tokenizer from this existing checkpoint tree.
    os.chdir(HISTORY)
    protocol = json.loads((HISTORY/'configs/protocol_v1.json').read_text())
    args = Namespace(official_src=OFFICIAL,
        model_path=Path('/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl'),
        model_sha256=protocol['model_sha256'])
    verify_code_identity(args, protocol, require_frozen=True)
    if sha(args.model_path) != args.model_sha256:
        raise ValueError('Official base checkpoint changed')
    predict, runtime = initialize_model(args, protocol)
    # The frozen runner returns a predictor closure. Read its live model without
    # copying or modifying the already frozen initialization/IO implementation.
    model = inspect.getclosurevars(predict).nonlocals['model']
    return predict, model, runtime


def main():
    torch.set_num_threads(4)
    predict, model, runtime = load_base()
    rows = [json.loads(x) for x in (HISTORY/'audit/data_long_v1_frames.jsonl').read_text().splitlines()]
    chosen = sorted((r for r in rows if r['scene']=='scene-1081' and
        r['reconstruction_step']==30000 and r['edit_mode']=='multi'),key=lambda r:r['frame_index'])
    chosen = [chosen[i] for i in (0,5,len(chosen)-1)]
    result = []
    for row in chosen:
        directory = HISTORY/'runs/long_v1'/row['sequence_id']/'step30000/multi/A0'
        predictions = [json.loads(x) for x in (directory/'predictions.jsonl').read_text().splitlines()]
        expected = next(x for x in predictions if x['frame_index']==row['frame_index'])
        if sha(expected['output_path']) != expected['output_sha256']:
            raise ValueError('Previously verified baseline output changed')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            image, forward = predict(row, [])
        with Image.open(expected['output_path']) as reference:
            equal = np.array_equal(np.asarray(image),np.asarray(reference))
        result.append(dict(scene=row['scene'],frame_index=row['frame_index'],
            same_saved_rgb=bool(equal),reference_sha256=expected['output_sha256'],forward=forward))
    passed = all(x['same_saved_rgb'] for x in result)
    receipt = dict(status='passed' if passed else 'failed',
        scope='Autocast compatibility for existing adapter inference, not a memory optimization or quality experiment',
        model_sha256=sha('/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl'),
        predictor_file_sha256=sha(HISTORY/'scripts/run_inference.py'),
        protocol_sha256=sha(HISTORY/'configs/protocol_v1.json'),
        code_sha256=sha(__file__), comparisons=result, runtime=runtime)
    save(ROOT/'audit/adapter_baseline_bridge_v1.json',receipt)
    print(json.dumps({'status':receipt['status'],'comparisons':result}),flush=True)
    if not passed:
        raise RuntimeError('Adapter autocast differs from shared baseline; formal adapter inference not authorized by this witness')


if __name__=='__main__':
    main()
