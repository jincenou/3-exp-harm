"""Frozen full-image CLIP semantics and DA-CLIP degradation, identical pixel views."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
from .prepare import BASE,RUN,sha

sys.path.insert(0,'/mnt/ojc/workplace2/dh_scene/code')
from features import DAClipFeatures,WEIGHT_SHA

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)

class Inputs(Dataset):
    def __init__(self,rows): self.rows=rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        with Image.open(row['input']) as im:
            rgb=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32).copy()/255
        x=torch.from_numpy(rgb).permute(2,0,1)
        mean=x.new_tensor((.48145466,.4578275,.40821073))[:,None,None]
        std=x.new_tensor((.26862954,.26130258,.27577711))[:,None,None]
        return row['pair_id'],(x-mean)/std

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['development','test'],default='development')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=8)
    a=p.parse_args()
    if not 0<=a.shard<a.shards:raise ValueError('Invalid shard')
    if a.stage=='test' and not (RUN/'routing/lock.json').exists():raise RuntimeError('Router must be locked before test extraction')
    manifests=[RUN/f'data/{s}.jsonl' for s in (['train','val'] if a.stage=='development' else ['test','night'])]
    rows=sum((list(map(json.loads,p.open())) for p in manifests),[])[a.shard::a.shards]
    out=RUN/f'features/{a.stage}/shard_{a.shard}';out.mkdir(parents=True,exist_ok=True)
    identity={'source_sha256':sha(__file__),'manifests':{str(p):sha(p) for p in manifests},'shard':a.shard,'shards':a.shards,
              'weight_sha256':WEIGHT_SHA,'preprocessing':'full RGB BICUBIC 224 square; CLIP normalize; FP16 autocast, normalized FP32 features'}
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity:raise RuntimeError('Extraction identity changed')
    save(out/'identity.json',identity)
    done=set()
    for path in out.glob('chunk_*.npz'):
        with np.load(path) as z:
            if not np.isfinite(z['semantic']).all() or not np.isfinite(z['degradation']).all():raise ValueError('Invalid saved features')
            done.update(z['ids'].tolist())
    remaining=[r for r in rows if r['pair_id'] not in done]
    if not remaining:
        if not (out/'complete.json').exists():raise RuntimeError('Chunks present without complete receipt')
        return
    torch.set_num_threads(2)
    encoder=DAClipFeatures('/mnt/ojc/workplace2/dh_scene/models/daclip_ViT-B-32.pt',torch.device('cuda:0'))
    model=encoder.model
    loader=DataLoader(Inputs(remaining),batch_size=32,num_workers=2,pin_memory=True)
    started=time.monotonic();count=len(done);chunk=len(list(out.glob('chunk_*.npz')));verified=False
    with torch.inference_mode():
        for ids,x in loader:
            x=x.contiguous().cuda(non_blocking=True)
            with torch.autocast('cuda',dtype=torch.float16):
                semantic=model.encode_image(x,control=False)
                degradation,_=model.visual_control(x,output_hiddens=True)
                if not verified:
                    _,official=model.encode_image(x[:1],control=True)
                    direct,_=model.visual_control(x[:1],output_hiddens=True)
                    equivalence=float((official-direct).abs().max())
                    if equivalence!=0:raise RuntimeError('Author degradation equivalence failed')
                    verified=True
            sem=torch.nn.functional.normalize(semantic.float(),dim=-1).cpu().numpy()
            deg=torch.nn.functional.normalize(degradation.float(),dim=-1).cpu().numpy()
            if not np.isfinite(sem).all() or not np.isfinite(deg).all():raise RuntimeError('Nonfinite feature')
            path=out/f'chunk_{chunk:05d}.npz';tmp=path.with_suffix('.part')
            with tmp.open('wb') as f:np.savez(f,ids=np.asarray(ids),semantic=sem,degradation=deg)
            tmp.replace(path);count+=len(ids);chunk+=1
            if chunk%10==0 or count==len(rows):
                note={'count':count,'total':len(rows),'seconds':time.monotonic()-started}
                save(out/'progress.json',note);print(json.dumps(note),flush=True)
    save(out/'complete.json',dict(identity,status='complete',records=count,author_degradation_max_abs=equivalence,
                                 source_inputs_only=True,dimensions={'semantic':512,'degradation':512}))

if __name__=='__main__':main()
