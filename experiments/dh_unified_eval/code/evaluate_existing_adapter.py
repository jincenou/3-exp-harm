"""Use the identical frozen metric extractor for aligned adapter predictions."""
import argparse
import fcntl
import json
from pathlib import Path

from core_metrics import ROOT, digest, extract, frame_id, read_rows, save, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',required=True)
    parser.add_argument('--metric',choices=['fid','fvd','lpips'],required=True)
    args=parser.parse_args();args.limit=0
    protocol=ROOT/'configs/core_metrics_v1.json';cfg=json.loads(protocol.read_text())
    acfg_path=ROOT/'configs/existing_adapters_v2.json';acfg=json.loads(acfg_path.read_text())
    if acfg['core_metric_protocol_sha256']!=sha(protocol) or cfg['code_sha256']!=sha(ROOT/'code/core_metrics.py'):
        raise ValueError('Shared extractor or metric protocol changed')
    manifest=Path(cfg['manifest'])
    if sha(manifest)!=cfg['manifest_sha256']:raise ValueError('Common manifest changed')
    rows=sorted((r for r in read_rows(manifest) if r['reconstruction_step']==30000 and
        r['edit_mode']=='multi'),key=lambda r:(r['sequence_id'],r['frame_index']))
    directories=sorted((ROOT/'predictions'/args.method).glob('shard_*'))
    if not directories:raise ValueError('No completed prediction shards')
    records={};receipts={}
    for directory in directories:
        identity=json.loads((directory/'identity.json').read_text())
        summary=json.loads((directory/'summary.json').read_text())
        if (identity['config_sha256']!=sha(acfg_path) or identity['engineering'] or
            identity['method']!=args.method or summary['status']!='complete' or summary['engineering'] or
            summary['identity_sha256']!=sha(directory/'identity.json') or
            summary['predictions_sha256']!=sha(directory/'predictions.jsonl') or identity['shards']!=len(directories)):
            raise ValueError('Uncommitted, partial or mismatched adapter run')
        local=read_rows(directory/'predictions.jsonl')
        if [x['id'] for x in local]!=identity['expected_ids'] or len(local)!=summary['frames']:
            raise ValueError('Prediction coverage differs from its committed plan')
        for record in local:
            if record['id'] in records:raise ValueError('Duplicate prediction ID')
            records[record['id']]=record
        receipts[str(directory)]=sha(directory/'summary.json')
    if set(records)!={frame_id(r) for r in rows}:
        raise ValueError('Methods do not have identical physical exposures')
    source=[]
    for row in rows:
        record=records[frame_id(row)]
        if row['frame_index']<cfg['burn_in']:continue
        for name in ['scene','log_token','camera','sample_data_token','timestamp_us','reconstruction_step','edit_mode']:
            if record[name]!=row[name]:raise ValueError('Pairing mismatch: '+name)
        if (record['input_sha256']!=row['file_sha256']['input'] or record['gt_sha256']!=row['file_sha256']['gt'] or
            record['engineering'] or record['forward']['dit_forward_count']!=1 or record['forward']['input_shape']!=[1,3,1,576,1024]):
            raise ValueError('Prediction input or compute protocol differs')
        source.append(dict(id=record['id'],scene=record['scene'],log_token=record['log_token'],
            position=record['frame_index'],timestamp_us=record['timestamp_us'],path=record['path'],sha256=record['sha256'],
            gt=row['paths']['gt'],gt_sha256=row['file_sha256']['gt']))
    if len(source)!=cfg['expected_frames_per_condition']:raise ValueError('Different evaluated frame count')
    label=args.method+'_step30000_multi';target=ROOT/'results'/label/args.metric
    target.mkdir(parents=True,exist_ok=True)
    identity=dict(protocol_sha256=sha(protocol),code_sha256=cfg['code_sha256'],
        adapter_entry_sha256=sha(__file__),adapter_protocol_sha256=sha(acfg_path),
        method=args.method,metric=args.metric,limit=0,sources_sha256=digest(source),
        prediction_summary_hashes=receipts,protocol_is_complete_seven_metric_system=False)
    with (target/'.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=target/'receipt.json'
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['identity']!=identity or old['output_sha256']!=sha(target/'values.npz'):
                raise ValueError('Existing metric identity changed')
            print(json.dumps({'status':'reused_verified_cache','target':str(target)}));return
        save(target/'sources.json',source);save(target/'identity.json',identity)
        runtime=extract(args,cfg,source,target)
        save(receipt,dict(status='complete',identity=identity,runtime=runtime,
            output_sha256=sha(target/'values.npz'),sources_file_sha256=sha(target/'sources.json'),
            per_frame_sha256=sha(target/'per_frame.json') if args.metric=='lpips' else None))
        print(json.dumps({'status':'complete','method':args.method,'metric':args.metric,**runtime}),flush=True)


if __name__=='__main__':main()
