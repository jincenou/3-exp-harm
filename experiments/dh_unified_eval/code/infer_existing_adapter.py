"""Common-image inference of previously completed adapters on their original base."""
import argparse
import fcntl
import importlib
import json
from pathlib import Path
import sys

import torch

from adapter_baseline_bridge import HISTORY, load_base
from adapter_runtime import scope_adapter_autocast
from core_metrics import ROOT, frame_id, read_rows, save, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',required=True)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if not 0<=args.shard<args.shards or args.limit<0:
        raise ValueError('Invalid shard or limit')
    config_path=ROOT/'configs/existing_adapters_v2.json'
    cfg=json.loads(config_path.read_text());method=cfg['methods'][args.method]
    if cfg['code_sha256']!=sha(__file__):
        raise ValueError('Adapter inference code changed')
    witness_path=ROOT/'audit/adapter_runtime_v2.json'
    witness=json.loads(witness_path.read_text())
    if witness['status']!='passed' or witness['runtime_code_sha256']!=sha(ROOT/'code/adapter_runtime.py') or witness['shared_loader_code_sha256']!=sha(ROOT/'code/adapter_baseline_bridge.py'):
        raise ValueError('Common baseline output compatibility has not passed')
    for path,expected in cfg['shared_source_hashes'].items():
        if sha(path)!=expected:raise ValueError('Shared source changed: '+path)
    for path,expected in method['source_hashes'].items():
        if sha(path)!=expected:raise ValueError('Method source changed: '+path)
    if sha(cfg['manifest'])!=cfg['manifest_sha256']:
        raise ValueError('Common manifest changed')
    rows=sorted((r for r in read_rows(cfg['manifest']) if r['reconstruction_step']==30000 and
        r['edit_mode']=='multi'),key=lambda r:(r['sequence_id'],r['frame_index']))
    if len(rows)!=695:raise ValueError('Expected 695 common physical exposures')
    rows=rows[args.shard::args.shards]
    selected=rows[:args.limit] if args.limit else rows
    output=ROOT/('engineering_adapters' if args.limit else 'predictions')/args.method/f'shard_{args.shard:02d}'
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (output/'identity.json').exists():
            raise FileExistsError('Run exists; inspect committed records before any restart')
        identity=dict(method=args.method,method_provenance=method,config_sha256=sha(config_path),
            code_sha256=sha(__file__),manifest_sha256=cfg['manifest_sha256'],
            core_metric_protocol_sha256=cfg['core_metric_protocol_sha256'],
            witness_sha256=sha(witness_path),shard=args.shard,shards=args.shards,
            limit=args.limit,engineering=bool(args.limit),history_frames=0,
            current_input_protocol='Same frozen history-runner preprocessing and output PNG conversion',
            expected_ids=[frame_id(r) for r in selected])
        save(output/'identity.json',identity)
        torch.set_num_threads(4)
        predict,model,runtime=load_base()
        code_root=Path(method['project_root'])/'code'
        sys.path.insert(0,str(code_root))
        weights=[torch.load(path,map_location='cpu',weights_only=False) for path in method['checkpoints']]
        router=None
        if method['family']=='moe':
            module=importlib.import_module('experts')
            modules=module.insert_experts(model,method['original_method'])
            if weights[0]['method']!=method['original_method'] or weights[0]['step']!=1500:
                raise ValueError('MoE method or update budget differs')
            module.load_adapter(model,weights[0]['adapter'])
        else:
            module=importlib.import_module('adapters')
            original_cfg=json.loads(Path(method['original_config']).read_text())
            if any(w['identity']['config_sha256']!=sha(method['original_config']) for w in weights):
                raise ValueError('Scene adapter config differs')
            ranks={w['identity']['rank'] for w in weights}
            if len(ranks)!=1:raise ValueError('Expert ranks differ')
            modules=module.insert_adapters(model,next(iter(ranks)),original_cfg['lora_alpha'],
                original_cfg['seed'],original_cfg['layers'])
            if len(weights)==1:
                module.load_adapter(model,weights[0]['adapter'])
            else:
                if len({w['identity']['init_sha256'] for w in weights})!=1:
                    raise ValueError('Expert initializations differ')
                module.load_bank(model,[w['adapter'] for w in weights])
                if method['original_method']=='mean':
                    module.set_route(model,weights=[1/len(weights)]*len(weights))
                else:
                    module.set_route(model,index=0)
                    from routing import ImageRouter
                    router=ImageRouter(method['router'],model,len(weights),
                        permuted=method['original_method']=='permuted')
        scope_adapter_autocast(modules)
        model.eval().requires_grad_(False)
        for name,m in model.named_modules():
            if m.training and name in {'unet.conditioner.embedders.fps','unet.conditioner.embedders.padding_mask','unet.conditioner.embedders.text'}:
                torch.nn.Module.train(m,False)
        if any(p.requires_grad for p in model.parameters()) or any(m.training for m in model.modules()):
            raise ValueError('Evaluation model is not frozen')
        runtime['adapter_parameters']={n:list(p.shape) for n,p in model.named_parameters() if
            p.dtype==torch.float32}
        save(output/'runtime.json',runtime)
        records=[]
        with (output/'predictions.jsonl').open('x') as journal:
            for row in selected:
                if sha(row['paths']['input'])!=row['file_sha256']['input']:
                    raise ValueError('Current input changed')
                if router:router.prepare(row['paths']['input'])
                image,forward=predict(row,[])
                path=output/'images'/row['sequence_id']/f"{row['frame_index']:06d}.png"
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.tmp.png');image.save(tmp);tmp.replace(path)
                record=dict(id=frame_id(row),scene=row['scene'],log_token=row['log_token'],
                    camera=row['camera'],sample_data_token=row['sample_data_token'],
                    frame_index=row['frame_index'],timestamp_us=row['timestamp_us'],
                    reconstruction_step=30000,edit_mode='multi',path=str(path),sha256=sha(path),
                    gt=row['paths']['gt'],gt_sha256=row['file_sha256']['gt'],
                    input_path=row['paths']['input'],input_sha256=row['file_sha256']['input'],
                    engineering=bool(args.limit),selected_expert=router.last_index if router else None,
                    method=args.method,forward=forward)
                journal.write(json.dumps(record,ensure_ascii=False)+'\n');journal.flush()
                records.append(record)
                if len(records)%25==0 or len(records)==len(selected):
                    print(json.dumps(dict(method=args.method,shard=args.shard,done=len(records),total=len(selected))),flush=True)
        if router:router.close()
        save(output/'summary.json',dict(status='complete',frames=len(records),
            identity_sha256=sha(output/'identity.json'),predictions_sha256=sha(output/'predictions.jsonl'),
            engineering=bool(args.limit),core_metric_protocol_sha256=cfg['core_metric_protocol_sha256']))


if __name__=='__main__':
    main()
