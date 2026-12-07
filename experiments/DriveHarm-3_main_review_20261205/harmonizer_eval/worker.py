"""One GPU per worker; frozen inference, exact-version metric subprocess, atomic chunks."""
import argparse
import hashlib
import os
import subprocess
import time
import numpy as np
import torch
from .common import *
from .runtime import SingleStepHarmonizer
from .score_server import receive,send


class MetricClient:
    def __init__(self):
        self.process=subprocess.Popen([str(ROOT/'.venv-score/bin/python'),'-u','-B','-m','harmonizer_eval.score_server'],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
        self.ready=receive(self.process.stdout)
        if not self.ready or not self.ready.get('ready'):raise RuntimeError('Metric process startup failed')
    def score(self,pictures,row,parity=False):
        send(self.process.stdin,{'pixels':np.stack([np.asarray(p) for p in pictures]),
              'box':row['box'] if row['asset_pair_valid'] else None,
              'common_box':row['common_box'],'region':row['experiment']=='B','parity':parity})
        result=receive(self.process.stdout)
        if result is None:raise RuntimeError('Metric process exited')
        return result
    def close(self):
        self.process.stdin.close()
        if self.process.wait(timeout=30)!=0:raise RuntimeError('Metric process failed')


def main():
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['val','rest','benchmark'],required=True)
    parser.add_argument('--rank',type=int,default=0);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--limit',type=int);parser.add_argument('--block-size',type=int,default=16)
    args=parser.parse_args()
    lock=(RUN/'logs'/f'worker_{args.phase}_{args.rank}.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX)
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    protocol=read_json(RUN/'protocol.json');protocol_hash=sha(RUN/'protocol.json')
    assert protocol['runtime_sources']==source_identity(),'Runtime changed after protocol freeze'
    allrows=lines(RUN/'manifests/records.jsonl')
    assert sha(RUN/'manifests/records.jsonl')==protocol['records_sha256']
    if args.phase=='rest':assert (RUN/'audit/selection_lock.json').exists()
    rows=[r for r in allrows if (r['split']=='val' if args.phase in ('val','benchmark') else r['split']!='val')]
    rows=rows[args.rank::args.workers]
    if args.limit:rows=rows[:args.limit]
    directory=RUN/'features'/args.phase
    directory.mkdir(parents=True,exist_ok=True)
    pending=[]
    for offset in range(0,len(rows),args.block_size):
        block=rows[offset:offset+args.block_size]
        path=directory/f'r{args.rank:02d}_{offset:06d}.npz'
        receipt=path.with_suffix('.json')
        if receipt.exists():
            note=read_json(receipt)
            assert note['protocol_sha256']==protocol_hash and note['ids']==[r['id'] for r in block]
            assert note['sha256']==sha(path)
        else:pending.append((path,block))
    if not pending:print('WORKER_COMPLETE existing',flush=True);return
    runner=SingleStepHarmonizer();client=MetricClient()
    save_json(RUN/'audit'/f'score_environment_{args.phase}_{args.rank}.json',client.ready)
    total=0;started=time.monotonic()
    try:
        with torch.inference_mode():
            for path,block in pending:
                features=[];dino=[];common=[];regions=[];hashes=[];events=[]
                for row in block:
                    src=image(row['paths']['input'],row['sha256']['input'])
                    gt=image(row['paths']['gt'],row['sha256']['gt'])
                    predictions,event=runner.predict(src)
                    pictures=[gt,src,*predictions]
                    values=client.score(pictures,row,parity=total==0 and row['asset_pair_valid'])
                    features.append(values['features'])
                    dino.append(values['dino'] if values['dino'] is not None else np.full((7,2),np.nan,np.float32))
                    common.append(values['dino_common'] if values['dino_common'] is not None else np.full((7,2),np.nan,np.float32))
                    regions.append(values['region'] if values['region'] is not None else np.full((5,2048),np.nan,np.float32))
                    hashes.append([hashlib.sha256(np.asarray(p).tobytes()).hexdigest() for p in pictures])
                    events.append(event)
                    if total==0 or (row['index']%2000==0):
                        dest=RUN/'visuals'/row['id'];dest.mkdir(exist_ok=True)
                        for name,p in zip(['gt','input',*(f't{t}' for t in GRID)],pictures):p.save(dest/(name+'.png'))
                    total+=1
                temp=path.with_suffix('.part')
                with temp.open('wb') as f:
                    np.savez_compressed(f,indices=np.asarray([r['index'] for r in block]),ids=np.asarray([r['id'] for r in block]),
                        features=np.stack(features),dino=np.stack(dino),dino_common=np.stack(common),region=np.stack(regions),
                        rgb_sha256=np.asarray(hashes))
                temp.replace(path)
                save_json(path.with_suffix('.json'),{'protocol_sha256':protocol_hash,'sha256':sha(path),
                    'ids':[r['id'] for r in block],'logical_predictions':len(block)*6,'actual_dit_calls':len(block)*6,
                    'events_first_record':events[0], 'invalid_asset_records':sum(not r['asset_pair_valid'] for r in block)})
                progress={'phase':args.phase,'rank':args.rank,'completed_new':total,'assigned':len(rows),
                          'seconds':time.monotonic()-started,'seconds_per_record':(time.monotonic()-started)/total}
                save_json(RUN/'logs'/f'progress_{args.phase}_{args.rank}.json',progress)
                print('PROGRESS',json.dumps(progress),flush=True)
    finally:client.close()
    print('WORKER_COMPLETE',args.phase,args.rank,total,flush=True)


if __name__=='__main__':main()
