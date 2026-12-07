"""Fixed preselected held-out B0 evidence, separate from complete formal evaluation."""
import csv
import json
import torch
import lpips
from PIL import Image
from common import ROOT,build,save_json,sha
from data import Pairs
from evaluate import metrics

def save_image(tensor,path):
    rgb=((tensor.detach().float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).cpu().numpy()
    Image.fromarray(rgb).save(path)

def main():
    out=ROOT/'baseline';out.mkdir(exist_ok=True)
    assert not (out/'summary.json').exists()
    ids=json.loads((ROOT/'audit/eval_visual_ids.json').read_text())
    data=Pairs(ROOT/'audit/test.jsonl');lookup={r['exposure_id']:i for i,r in enumerate(data.rows)}
    model,_=build('B0');metric=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    calls=[0]
    def count(*unused):calls[0]+=1
    model.unet.dit.register_forward_hook(count)
    with torch.inference_mode():
        def evaluate(sample_id):
            sample=data[lookup[sample_id]];dest=out/sample_id;dest.mkdir(exist_ok=True)
            source=sample['source'][None].cuda().to(torch.bfloat16);gt=sample['target'][None].cuda()
            calls[0]=0
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(source).squeeze(2)
            assert calls[0]==1 and torch.isfinite(pred).all()
            save_image(source[0,:,0],dest/'input.png');save_image(gt[0],dest/'gt.png');save_image(pred[0],dest/'B0.png')
            return dict(id=sample_id,scene=sample['scene'],camera=sample['camera'],**metrics(pred,gt,metric))
        rows=list(map(evaluate,ids))
    with (out/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_json(out/'summary.json',dict(status='passed',frames=len(rows),ids=ids,
        manifest_sha256=sha(ROOT/'audit/test.jsonl'),single_dit_call=True,history_frames=0,
        fixed_before_training=True,formal_full_test=False,metric_scope='fixed engineering evidence only'))

if __name__=='__main__':main()
