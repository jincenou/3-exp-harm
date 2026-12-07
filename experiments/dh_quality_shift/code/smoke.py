"""Recheck exact old B0, 250/750/250 state isolation, and dense-grid hook support."""
import hashlib
import json
import time
import torch
from PIL import Image
import numpy as np
from engine import *


def parameter_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode()); h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    old_smoke=json.loads((OLD/'audit/smoke.json').read_text())
    sample_id=old_smoke['sample_id']
    row=next(r for r in map(json.loads,(OLD/'audit/test.jsonl').read_text().splitlines()) if r['exposure_id']==sample_id)
    protocol=json.loads((OLD/'audit/protocol.json').read_text())
    assert sha(core.WEIGHTS)==protocol['weights_sha256']
    for name in ('input','gt'):
        assert sha(row['paths'][name])==row['files'][name]['sha256']
    runner=Runner(); before=parameter_hash(runner.model)
    events=[]; outputs=[]
    with torch.inference_mode():
        source=load_image(row['paths']['input'])[None,:,None].cuda().to(torch.bfloat16)
        gt=load_image(row['paths']['gt'])[None].cuda()
        for index,t in enumerate([250,750,250,50,100,175,350,500,275,300,325]):
            out,event=runner.predict(source,t)
            event.update(metrics(out,gt,runner.perceptual))
            rgb=rgb_bytes(out)
            event['prediction_rgb_sha256']=hashlib.sha256(rgb.tobytes()).hexdigest()
            save_rgb(rgb,ROOT/'audit/smoke_images'/f'{index}_tau{t}.png')
            events.append(event); outputs.append(out.float().cpu())
    assert torch.equal(outputs[0],outputs[2])
    old_path=OLD/'audit/smoke_images/0_tau_250.png'
    with Image.open(old_path) as im:
        old_rgb=np.asarray(im)
    with Image.open(ROOT/'audit/smoke_images/0_tau250.png') as im:
        new_rgb=np.asarray(im)
    assert np.array_equal(old_rgb,new_rgb)
    old_values=old_smoke['events'][0]
    diffs={m:events[0][m]-old_values[m] for m in ('lpips','psnr','ssim')}
    assert max(abs(x) for x in diffs.values())<1e-6
    after=parameter_hash(runner.model)
    assert before==after==protocol['frozen_parameters_sha256']
    result=dict(status='passed',time=time.time(),numerical_identity=numerical_identity(),
                sample_id=sample_id,engineering_only_seen_test_sample=True,
                old_png_max_abs=0,repeat_250_max_abs=0,metric_deltas=diffs,
                frozen_before=before,frozen_after=after,events=events)
    save_json(ROOT/'audit/smoke.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
