"""Full shared outputs; predicted/known/swapped routes select exact expert outputs."""
import argparse
import fcntl
import json
import time
import torch
from harmonizer_eval.common import image,lines,save_json,sha
from .prepare import BASE,RUN,CODE
from .runtime import ImageRouter,specification
from .shared_runtime import SharedScene

MANIFEST=BASE/'runs/shared_moe_512x288_20261205/records.jsonl'
METHODS=('A0','common','uniform8','uniform16','E0','E1')

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4)
    a=p.parse_args();rows=lines(MANIFEST)[a.shard::a.shards];cfg,path=specification(a.method)
    if json.loads((RUN/'audit/shared_preflight.json').read_text())['status']!='passed':raise RuntimeError('Shared preflight required')
    old=json.loads((BASE/'runs/shared_moe_512x288_20261205/methods/moe_B3/model_card.json').read_text())
    card={'model_id':'scene_'+a.method,'checkpoint_identity':'scene_'+a.method,'method':a.method,
          'checkpoints':[{'path':cfg['checkpoint'],'sha256':cfg['checkpoint_sha256']}]+([{'path':str(path),'sha256':sha(path)}] if path else []),
          'inference':old['inference'],'benchmark_protocol_sha256':sha(RUN/'protocol.json'),
          'shared_reference_protocol_sha256':old['benchmark_protocol_sha256'],
          'data_qualification':'Shared logs excluded from all new training; historical test inspection retained; official pretraining membership unknown',
          'training':{'train_manifest_sha256':sha(RUN/'data/train.jsonl'),'resolution_wh':[1024,576],'history_frames':0,'timestep':250},
          'records_sha256':sha(MANIFEST),'source_sha256':{name:sha(CODE/name) for name in ['shared_worker.py','shared_runtime.py','adapters.py','runtime.py']}}
    out=RUN/f'shared/{a.method}';out.mkdir(parents=True,exist_ok=True)
    h=(out/f'worker_{a.shard}.lock').open('w');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=(out/'card.lock').open('w');fcntl.flock(c,fcntl.LOCK_EX)
    if (out/'model_card.json').exists():
        if json.loads((out/'model_card.json').read_text())!=card:raise RuntimeError('Model identity changed')
    else:save_json(out/'model_card.json',card)
    fcntl.flock(c,fcntl.LOCK_UN);identity=sha(out/'model_card.json')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    runner=SharedScene(a.method);router=ImageRouter() if a.method=='E0' else None
    versions={n:v._version for n,v in runner.model.named_parameters()};started=time.monotonic()
    for i,row in enumerate(rows):
        dest=out/'records'/f"{row['id']}.json";png=out/'predictions'/f"{row['id']}.png"
        if dest.exists():
            note=json.loads(dest.read_text())
            if note['model_card_sha256']!=identity or sha(png)!=note['prediction_sha256']:raise RuntimeError('Shared resume identity changed')
        else:
            current=image(row['paths']['input'],row['sha256']['input']);choice=router.predict_path(row['paths']['input']) if router else None
            prediction,event=runner.predict_frame(current)
            if event['dit_calls']!=1 or event['denoise_calls']!=1 or event['history_frames']!=0:raise RuntimeError('Not single-step h0')
            png.parent.mkdir(exist_ok=True);temp=png.with_suffix('.part');prediction.save(temp,format='PNG');temp.replace(png)
            note={'id':row['id'],'model_id':card['model_id'],'model_card_sha256':identity,'input_sha256':row['sha256']['input'],
                  'prediction_path':str(png),'prediction_sha256':sha(png),'event':event,'frame_index':row['frame_index'],
                  'timestamp_us':row['timestamp_us'],'history_ids':[],'input_router':choice}
            save_json(dest,note)
        if (i+1)%100==0 or i+1==len(rows):
            progress={'completed':i+1,'expected':len(rows),'seconds':time.monotonic()-started}
            save_json(out/f'progress_{a.shard}.json',progress);print(json.dumps(progress),flush=True)
    if any(v.requires_grad or v._version!=versions[n] for n,v in runner.model.named_parameters()):raise RuntimeError('Inference updated parameters')
    save_json(out/f'complete_{a.shard}.json',{'status':'complete','records':len(rows),'shard':a.shard,'shards':a.shards,'model_card_sha256':identity})

if __name__=='__main__':main()
