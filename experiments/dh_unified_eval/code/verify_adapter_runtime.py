"""Require exact saved-image equivalence through zero adapter structures."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch

from adapter_baseline_bridge import HISTORY, load_base
from adapter_runtime import scope_adapter_autocast
from core_metrics import ROOT, read_rows, save, sha


def main():
    torch.set_num_threads(4)
    predict,model,runtime=load_base()
    rows=sorted((r for r in read_rows(HISTORY/'audit/data_long_v1_frames.jsonl')
        if r['scene']=='scene-1081' and r['reconstruction_step']==30000 and r['edit_mode']=='multi'),
        key=lambda r:r['frame_index'])
    chosen=[rows[i] for i in (0,5,len(rows)-1)]
    original_layers={i:model.unet.dit.blocks[i].mlp.layer2 for i in (4,9,14,19)}
    results=[]
    for kind in ['base_plain','scene_zero_adapter','moe_zero_adapter']:
        for i,layer in original_layers.items():model.unet.dit.blocks[i].mlp.layer2=layer
        modules={}
        if kind=='scene_zero_adapter':
            sys.path.insert(0,str(ROOT.parent/'dh_scene/code'))
            from adapters import insert_adapters
            modules=insert_adapters(model)
        elif kind=='moe_zero_adapter':
            sys.path.insert(0,str(ROOT.parent/'dh_moe/code'))
            from experts import insert_experts
            modules=insert_experts(model,'B3')
        scope_adapter_autocast(modules)
        for module in modules.values():module.eval().requires_grad_(False)
        for row in chosen:
            base=HISTORY/'runs/long_v1'/row['sequence_id']/'step30000/multi/A0'
            ref=next(r for r in read_rows(base/'predictions.jsonl') if r['frame_index']==row['frame_index'])
            if sha(ref['output_path'])!=ref['output_sha256']:
                raise ValueError('Reference output changed')
            image,forward=predict(row,[])
            with Image.open(ref['output_path']) as reference:
                equal=np.array_equal(np.asarray(image),np.asarray(reference))
            results.append(dict(kind=kind,frame_index=row['frame_index'],same_saved_rgb=bool(equal),
                reference_sha256=ref['output_sha256'],forward=forward))
    passed=all(r['same_saved_rgb'] for r in results)
    save(ROOT/'audit/adapter_runtime_v2.json',dict(status='passed' if passed else 'failed',
        comparisons=results,runtime=runtime,code_sha256=sha(__file__),
        runtime_code_sha256=sha(ROOT/'code/adapter_runtime.py'),
        shared_loader_code_sha256=sha(ROOT/'code/adapter_baseline_bridge.py'),
        interpretation='Zero adapter structures and their local precision contexts must reproduce all three saved baseline PNGs exactly; all actual trained weights still require complete-loading checks'))
    print(json.dumps({'status':'passed' if passed else 'failed',
        'comparisons':[{k:v for k,v in r.items() if k!='forward'} for r in results]}),flush=True)
    if not passed:raise RuntimeError('Formal adapter inference gate remains closed')


if __name__=='__main__':main()
