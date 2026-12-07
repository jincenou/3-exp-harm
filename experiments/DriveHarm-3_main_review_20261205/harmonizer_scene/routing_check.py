"""Check actual single-pass input routing against independently stored expert PNGs."""
from collections import defaultdict
import hashlib
import numpy as np
import torch
from harmonizer_eval.common import lines,read_json,save_json,image,sha
from .prepare import RUN,BASE
from .runtime import ImageRouter
from .shared_runtime import SharedScene
from .adapters import set_route

def main():
    rows=lines(BASE/'runs/shared_moe_512x288_20261205/records.jsonl')
    groups=defaultdict(list)
    for row in rows:groups[(row['scene'],row['cohort'],row['quality'])].append(row)
    selected=[g[len(g)//2] for g in groups.values()]
    runner=SharedScene('E0');router=ImageRouter();results=[]
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for row in selected:
        choice=router.predict_path(row['paths']['input']);expert=choice['expert']
        old=read_json(RUN/f"shared/E0/records/{row['id']}.json")['input_router']
        if expert!=old['expert'] or abs(choice['rain_wet_probability']-old['rain_wet_probability'])>1e-8:
            raise RuntimeError('Runtime route changed across jobs')
        set_route(runner.model,expert)
        if any(m.active_index!=expert or m.active_weights is not None for m in runner.adapters.values()):
            raise RuntimeError('Not all layers received the one image-level route')
        output,event=runner.predict_frame(image(row['paths']['input'],row['sha256']['input']))
        note=read_json(RUN/f"shared/E{expert}/records/{row['id']}.json")
        from PIL import Image
        with Image.open(note['prediction_path']) as expected:
            error=int(np.abs(np.asarray(output).astype(np.int16)-np.asarray(expected).astype(np.int16)).max())
        if error or event['dit_calls']!=1 or event['denoise_calls']!=1 or event['history_frames']!=0:
            raise RuntimeError('Direct routed execution differs from selected expert')
        results.append({'id':row['id'],'expert':expert,'probability':choice['rain_wet_probability'],
                        'pixel_max_error':error,'reference_sha256':sha(note['prediction_path']),'event':event})
    save_json(RUN/'audit/routing_execution.json',{'status':'passed','cases':results,
        'bank_sha256':sha(RUN/'training/bank/final.pt'),'classifier_sha256':sha(RUN/'routing/classifier.npz'),
        'source_sha256':sha(__file__),'interpretation':'Actual input-only classifier, one selected whole-image expert, one backbone call; PNG matches separately evaluated selected expert.'})
    print('DIRECT_IMAGE_ROUTING_PASSED',len(results),flush=True)

if __name__=='__main__':main()
