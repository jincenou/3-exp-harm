"""Common precision parity on a training sample; does not choose a model by scores."""
import gc
import json
import numpy as np
import torch
from PIL import Image
from harmonizer_eval.sequence_runtime import SequenceHarmonizer
from harmonizer_eval.common import image, sha, save_json
from .model import ROOT, CODE
from .shared_runtime import SharedRank


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    row=json.loads((ROOT/'data/train.jsonl').open().readline())
    current=image(row['input'],row['files']['input']['sha256'])
    base=SequenceHarmonizer('official')
    reference,event=base.predict_frame(current)
    reference=np.asarray(reference).copy()
    del base
    gc.collect();torch.cuda.empty_cache()
    uniform=None;results=[]
    for method in ('U','static','strength','rank'):
        runner=SharedRank(method,initial=True)
        versions={name:p._version for name,p in runner.model.named_parameters()}
        runner.enable_adapters(False)
        off,_=runner.predict_frame(current)
        np.testing.assert_array_equal(np.asarray(off),reference)
        runner.enable_adapters(True)
        picture,event=runner.predict_frame(current)
        repeated,_=runner.predict_frame(current)
        np.testing.assert_array_equal(np.asarray(picture),np.asarray(repeated))
        if uniform is None:uniform=np.asarray(picture).copy()
        np.testing.assert_array_equal(np.asarray(picture),uniform)
        with torch.inference_mode():
            full=runner.model(runner.tensor(current))[0,:,0].float().mul(.5).add(.5).clamp(0,1).mul(255).to(torch.uint8)
        np.testing.assert_array_equal(full.permute(1,2,0).cpu().numpy(),np.asarray(picture))
        if any(p.requires_grad or p._version!=versions[name] for name,p in runner.model.named_parameters()):
            raise RuntimeError('Shared preflight changed parameters')
        results.append({'method':method,'disabled_vs_official_pixel_error':0,'initial_vs_U_pixel_error':0,
                        'repeat_pixel_error':0,'full_forward_pixel_error':0,'event':event})
        print('SHARED_RANK_PREFLIGHT',method,flush=True)
        del runner
        gc.collect();torch.cuda.empty_cache()
    save_json(ROOT/'audit/shared_preflight.json',{'status':'passed','training_id':row['pair_id'],
        'results':results,'initial_weights_only':True,'source_sha256':{name:sha(CODE/name) for name in
        ('adapters.py','shared_runtime.py','shared_check.py')}})


if __name__=='__main__':main()
