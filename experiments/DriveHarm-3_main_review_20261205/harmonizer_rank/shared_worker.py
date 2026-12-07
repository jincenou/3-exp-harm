"""Export rank-study predictions into the existing shared scorer's exact interface."""
import argparse
import fcntl
import json
import time
from pathlib import Path
import numpy as np
import torch
from harmonizer_eval.common import ROOT as BASE,image,lines,save_json,sha
from .model import ROOT,CODE
from .shared_runtime import SharedRank


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=['U','static','strength','rank'],required=True)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    if not 0<=args.shard<args.shards:raise ValueError('Invalid shard')
    study=json.loads((ROOT/'protocol.json').read_text())
    manifest=Path(study['shared_records']['path'])
    if sha(manifest)!=study['shared_records']['sha256']:raise RuntimeError('Shared test members changed')
    check=json.loads((ROOT/'audit/shared_preflight.json').read_text())
    if check['status']!='passed':raise RuntimeError('Shared preflight missing')
    for name,expected in check['source_sha256'].items():
        if sha(CODE/name)!=expected:raise RuntimeError('Shared source changed after preflight')
    mode='static' if args.method=='U' else args.method
    cfg=study['methods'][mode]
    checkpoint=Path(cfg['initial_adapter']) if args.method=='U' else ROOT/f'training/{mode}/final.pt'
    existing=json.loads((BASE/'runs/shared_moe_512x288_20261205/methods/moe_B3/model_card.json').read_text())
    card={'model_id':'rankstudy_'+args.method,'checkpoint_identity':'rankstudy_'+args.method,
        'method':args.method,'checkpoints':[{'path':cfg['checkpoint'],'sha256':cfg['checkpoint_sha256']},
                                         {'path':str(checkpoint),'sha256':sha(checkpoint)}],
        'inference':existing['inference'],'benchmark_protocol_sha256':sha(ROOT/'protocol.json'),
        'shared_reference_protocol_sha256':existing['benchmark_protocol_sha256'],
        'data_qualification':'Shared three logs disjoint from original study train/val; historical test viewing retained; official pretraining unknown',
        'training':{'size_wh':[1024,576],'extra_updates':0 if args.method=='U' else 3208,
                    'initial_adapter_sha256':cfg['initial_adapter_sha256'],
                    'train_manifest_sha256':study['data_sha256']['train.jsonl'],
                    'val_manifest_sha256':study['data_sha256']['val.jsonl'],
                    'ledger_sha256':study['data_sha256']['ledger_uniform_02.jsonl'],
                    'base':'official Harmonizer; no trained3000 rebasing'},
        'source_sha256':{name:sha(CODE/name) for name in ('shared_worker.py','shared_runtime.py','adapters.py')},
        'records_sha256':sha(manifest)}
    out=ROOT/'shared_512'/args.method;out.mkdir(parents=True,exist_ok=True)
    handle=(out/f'worker_{args.shard}.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c_lock=(out/'card.lock').open('w');fcntl.flock(c_lock,fcntl.LOCK_EX)
    path=out/'model_card.json'
    if path.exists():
        if json.loads(path.read_text())!=card:raise RuntimeError('Shared model card changed')
    else:save_json(path,card)
    fcntl.flock(c_lock,fcntl.LOCK_UN)
    identity=sha(path)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    runner=SharedRank(args.method)
    rows=lines(manifest)[args.shard::args.shards]
    versions={name:p._version for name,p in runner.model.named_parameters()}
    started=time.monotonic()
    for index,row in enumerate(rows):
        dest=out/'records'/f"{row['id']}.json";png=out/'predictions'/f"{row['id']}.png"
        if dest.exists():
            note=json.loads(dest.read_text())
            if note['model_card_sha256']!=identity or note['input_sha256']!=row['sha256']['input'] or sha(png)!=note['prediction_sha256']:
                raise RuntimeError('Shared prediction identity mismatch')
        else:
            current=image(row['paths']['input'],row['sha256']['input'])
            prediction,event=runner.predict_frame(current)
            png.parent.mkdir(parents=True,exist_ok=True)
            temp=png.with_suffix('.part');prediction.save(temp,format='PNG');temp.replace(png)
            note={'id':row['id'],'model_id':card['model_id'],'model_card_sha256':identity,
                'input_sha256':row['sha256']['input'],'prediction_path':str(png),'prediction_sha256':sha(png),
                'event':event,'frame_index':row['frame_index'],'timestamp_us':row['timestamp_us'],'history_ids':[]}
            save_json(dest,note)
        if note['event']['dit_calls']!=1 or note['event']['denoise_calls']!=1 or note['event']['history_frames']!=0:
            raise RuntimeError('Shared inference did not preserve single step and h0')
        if (index+1)%100==0 or index+1==len(rows):
            progress={'method':args.method,'shard':args.shard,'completed':index+1,'expected':len(rows),'seconds':time.monotonic()-started}
            save_json(out/f'progress_{args.shard}.json',progress);print('SHARED_RANK_PROGRESS',progress,flush=True)
    if any(p.requires_grad or p._version!=versions[name] for name,p in runner.model.named_parameters()):
        raise RuntimeError('Shared inference updated weights')
    save_json(out/f'complete_{args.shard}.json',{'status':'complete','records':len(rows),'shard':args.shard,'shards':args.shards,
        'model_card_sha256':identity,'parameters_unchanged':True})


def collect(method):
    study=json.loads((ROOT/'protocol.json').read_text());rows=lines(study['shared_records']['path'])
    out=ROOT/'shared_512'/method;identity=sha(out/'model_card.json');scores=[];notes=[]
    for row in rows:
        note=json.loads((out/'records'/f"{row['id']}.json").read_text())
        if note['model_card_sha256']!=identity or sha(note['prediction_path'])!=note['prediction_sha256']:
            raise RuntimeError('Collected prediction identity mismatch')
        notes.append(note)
        if row['score']:
            record={k:row[k] for k in ('id','scene','log_token','split','cohort','quality','asset_valid','box','common_box',
                'source_sequence','frame_index','timestamp_us','camera','sample_data_token')}
            record.update(paths=dict(row['paths'],prediction=note['prediction_path']),
                          sha256=dict(row['sha256'],prediction=note['prediction_sha256']))
            scores.append(record)
    if len(notes)!=2780 or len(scores)!=2732:raise RuntimeError('Incomplete shared cohort')
    for name,data in (('scoring_manifest.jsonl',scores),('predictions.jsonl',notes)):
        dest=out/name;temp=dest.with_suffix('.part')
        temp.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in data));temp.replace(dest)
    save_json(out/'inference_complete.json',{'status':'complete','records':2780,'scored_records':2732,
        'scoring_manifest_sha256':sha(out/'scoring_manifest.jsonl'),'model_card_sha256':identity,
        'parameters_unchanged':True,'single_step_h0':True})


if __name__=='__main__':main()
