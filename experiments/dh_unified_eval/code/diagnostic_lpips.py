"""Apply the same LPIPS definition to fixed restart/perturbation windows."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

from core_metrics import ROOT,digest,extract,frame_id,read_rows,save,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family',choices=['official','trained'],required=True)
    p.add_argument('--step',type=int,choices=[5000,30000],required=True)
    p.add_argument('--edit',choices=['none','multi'],required=True)
    p.add_argument('--branch',choices=['restart','perturb'],required=True)
    p.add_argument('--reference',choices=['gt','clean'],default='gt')
    args=p.parse_args();args.metric='lpips';args.limit=0
    if args.reference=='clean' and args.branch!='perturb':raise ValueError('Clean comparison is only the local intervention')
    protocol=ROOT/'configs/core_metrics_v1.json';cfg=json.loads(protocol.read_text())
    if cfg['code_sha256']!=sha(ROOT/'code/core_metrics.py') or sha(cfg['manifest'])!=cfg['manifest_sha256']:
        raise ValueError('Common LPIPS protocol changed')
    sys.path.insert(0,str(ROOT.parent/'dh_history_rollout/scripts'))
    from make_diagnostic_videos import load_branch
    rows=[r for r in read_rows(cfg['manifest']) if r['reconstruction_step']==args.step and r['edit_mode']==args.edit]
    family=cfg['prediction_families'][args.family];source=[];provenance={}
    for sequence in sorted({r['sequence_id'] for r in rows}):
        part=sorted((r for r in rows if r['sequence_id']==sequence),key=lambda r:r['frame_index'])
        key=(sequence,args.step,args.edit);base=Path(family['root'])/sequence/f'step{args.step}'/args.edit
        header,records,selected,trace=load_branch(base,args.branch,key,part,family['manifest_sha256'])
        if header['model_sha256']!=family['model_sha256'] or header['protocol_sha256']!=family['protocol_canonical_sha256']:
            raise ValueError('Diagnostic source model or protocol differs')
        provenance[sequence]={args.branch:trace}
        if args.reference=='clean':
            _,clean,clean_rows,clean_trace=load_branch(base,'clean',key,part,family['manifest_sha256'])
            if [r['frame_index'] for r in clean_rows]!=[r['frame_index'] for r in selected]:
                raise ValueError('Intervention and control use different exposure windows')
            provenance[sequence]['clean']=clean_trace
        for index,(row,record) in enumerate(zip(selected,records)):
            gt=row['paths']['gt'] if args.reference=='gt' else clean[index]['output_path']
            gt_sha=row['file_sha256']['gt'] if args.reference=='gt' else clean[index]['output_sha256']
            source.append(dict(id=frame_id(row),scene=row['scene'],log_token=row['log_token'],
                position=row['frame_index'],timestamp_us=row['timestamp_us'],
                path=record['output_path'],sha256=record['output_sha256'],gt=gt,gt_sha256=gt_sha,
                diagnostic_offset=index,reference_role=args.reference,branch=args.branch,
                history_protocol_sha256=header['protocol_sha256']))
    label=f'{args.family}_{args.branch}_step{args.step}_{args.edit}_vs_{args.reference}'
    target=ROOT/'diagnostics'/label;target.mkdir(parents=True,exist_ok=True)
    identity=dict(scope='fixed_causal_diagnostic_windows_not_main_table',
        protocol_sha256=sha(protocol),metric='lpips',limit=0,code_sha256=sha(__file__),
        extractor_sha256=cfg['code_sha256'],family=args.family,step=args.step,edit=args.edit,
        branch=args.branch,reference=args.reference,sources_sha256=digest(source),source_provenance=provenance)
    with (target/'.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (target/'receipt.json').exists():raise FileExistsError('Completed diagnostic already exists')
        save(target/'identity.json',identity);save(target/'sources.json',source)
        runtime=extract(args,cfg,source,target)
        save(target/'receipt.json',dict(status='complete',identity=identity,runtime=runtime,
            values_sha256=sha(target/'values.npz'),per_frame_sha256=sha(target/'per_frame.json'),
            sources_sha256=sha(target/'sources.json')))
        print(json.dumps({'status':'complete','label':label,**runtime}),flush=True)


if __name__=='__main__':main()
