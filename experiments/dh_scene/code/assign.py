"""Assign new inputs using the frozen online router; no fitting or K selection."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch

from features import ROOT,sha,save_json
from routing import ImageRouter

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--ready',default=str(ROOT/'audit/features_ready.json'))
    parser.add_argument('--test-lock',help='Required for test rows after the method family is frozen on validation')
    args=parser.parse_args()
    ready=json.loads(Path(args.ready).read_text())
    if ready['status']!='passed':
        raise RuntimeError('Feature selection has not passed all required gates')
    metadata=Path(ready['router_metadata_path']);arrays=Path(ready['router_npz_path'])
    if sha(metadata)!=ready['router_metadata_sha256'] or sha(arrays)!=ready['router_npz_sha256']:
        raise RuntimeError('Frozen routing artifact identity changed')
    if ready['backend']!='daclip':
        raise ValueError('This assignment entry implements the selected, audited DA-CLIP route')
    rows=list(map(json.loads,Path(args.manifest).read_text().splitlines()))
    if not rows or len({row['id'] for row in rows})!=len(rows):
        raise ValueError('Empty or duplicated input manifest')
    manifest_sha=sha(args.manifest)
    has_test=any(row['split']=='test' for row in rows) or 'test' in Path(args.manifest).stem
    lock=None
    if has_test:
        if args.test_lock is None:
            raise RuntimeError('Test inputs require a validation-frozen method-family lock')
        lock=json.loads(Path(args.test_lock).read_text())
        required={'status':'passed','method_family_locked':True,'test_manifest_sha256':manifest_sha,'router_metadata_sha256':sha(metadata),'router_npz_sha256':sha(arrays)}
        if any(lock.get(key)!=value for key,value in required.items()):
            raise RuntimeError('Test lock does not cover this frozen manifest and router')
    output=Path(args.output)
    if output.exists():
        raise FileExistsError('Use a fresh assignment destination; existing evidence is preserved')
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.part')
    router=ImageRouter(metadata,torch.nn.Identity(),int(ready['k']))
    started=time.monotonic();groups=Counter()
    torch.cuda.reset_peak_memory_stats()
    with temporary.open('w') as handle,torch.inference_mode():
        for index,row in enumerate(rows):
            # The production ImageRouter does its image normalization, FP16 DA-CLIP
            # extraction and explicitly FP32 centroid arithmetic in this same call.
            router.prepare(row['input'])
            group=int(router.last_condition);groups[group]+=1
            record={'id':row['id'],'pair_id':row['id'],'split':row['split'],'group':group,'scene':row['scene'],'log':row['log'],'camera':row['camera']}
            handle.write(json.dumps(record,ensure_ascii=False)+'\n')
            if (index+1)%100==0:
                handle.flush()
                print(json.dumps({'rows':index+1,'total':len(rows),'seconds':time.monotonic()-started}),flush=True)
    torch.cuda.synchronize();router.close();temporary.replace(output)
    receipt={'status':'passed','operation':'frozen_input_assignment_only','fit_performed':False,'k_selection_performed':False,'rows':len(rows),'groups':dict(groups),'batch_size':1,'manifest_path':str(Path(args.manifest).resolve()),'manifest_sha256':manifest_sha,'ready_path':str(Path(args.ready).resolve()),'ready_sha256':sha(args.ready),'router_metadata_path':str(metadata),'router_metadata_sha256':sha(metadata),'router_npz_path':str(arrays),'router_npz_sha256':sha(arrays),'weights_path':str(ROOT/'models/daclip_ViT-B-32.pt'),'weights_sha256':sha(ROOT/'models/daclip_ViT-B-32.pt'),'code_sha256':sha(__file__),'routing_code_sha256':sha(ROOT/'code/routing.py'),'features_code_sha256':sha(ROOT/'code/features.py'),'output_sha256':sha(output),'test_lock_path':str(Path(args.test_lock).resolve()) if args.test_lock else None,'test_lock_sha256':sha(args.test_lock) if args.test_lock else None,'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
    save_json(output.with_suffix('.receipt.json'),receipt)
    print(json.dumps({'status':'passed','rows':len(rows),'groups':dict(groups)}),flush=True)

if __name__=='__main__':main()
