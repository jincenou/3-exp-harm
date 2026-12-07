"""Locked image-only classifier and checkpoint eligibility shared by evaluators."""
import json
import time
import numpy as np
import torch
from .prepare import RUN,CODE,sha
from .features import Inputs,DAClipFeatures

def specification(method):
    mode='bank' if method in ('E0','E1','known','predicted','swapped') else 'common' if method=='A0' else method
    cfg=json.loads((CODE/f'configs/{mode}.json').read_text())
    checkpoint=None if method=='A0' else RUN/f'training/{mode}/final.pt'
    return cfg,checkpoint

def eligible(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    protocol=json.loads((RUN/'protocol.json').read_text())
    if not checkpoint['complete'] or checkpoint['identity']['engineering'] or checkpoint['step']!=protocol['updates_per_stage'] or checkpoint['samples_consumed']!=protocol['samples_per_stage']:
        raise RuntimeError('Complete formal checkpoint required')
    if checkpoint['identity']['manifest_sha256']!=protocol['data_sha256']['train.jsonl']:
        raise RuntimeError('Checkpoint was trained on another split')
    return checkpoint

class ImageRouter:
    def __init__(self):
        self.lock=json.loads((RUN/'routing/lock.json').read_text())
        if sha(RUN/'routing/classifier.npz')!=self.lock['classifier_sha256']:raise RuntimeError('Classifier changed')
        self.params=dict(np.load(RUN/'routing/classifier.npz'))
        self.model=DAClipFeatures('/mnt/ojc/workplace2/dh_scene/models/daclip_ViT-B-32.pt',torch.device('cuda:0')).model

    @torch.inference_mode()
    def predict_path(self,path):
        tick=time.monotonic();_,x=Inputs([{'input':str(path),'pair_id':'inference'}])[0]
        with torch.autocast('cuda',dtype=torch.float16):
            x=x[None].cuda().contiguous();a=self.model.encode_image(x,control=False)
            b,_=self.model.visual_control(x,output_hiddens=True)
        a=torch.nn.functional.normalize(a.float(),dim=-1).cpu().numpy()
        b=torch.nn.functional.normalize(b.float(),dim=-1).cpu().numpy()
        mode=self.lock['representation'];x=a if mode=='semantic' else b if mode=='degradation' else np.concatenate([a,b],axis=1)
        z=(x-self.params['mean'])/self.params['scale'];logit=float((z@self.params['coef'].T+self.params['intercept'])[0,0])
        probability=float(torch.sigmoid(torch.tensor(logit,dtype=torch.float64)))
        return {'expert':int(logit>=0),'rain_wet_probability':probability,'seconds':time.monotonic()-tick,
                'classifier_sha256':self.lock['classifier_sha256'],'encoder_batch':1,'input_only':True}
