#!/usr/bin/env python3
"""Wait for the live video queue, then audit every completed long-video panel."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

from history_protocol import atomic_json,read_groups,sha256_file


ROOT=Path(__file__).resolve().parents[1]


def save_state(status,**extra):
    atomic_json(ROOT/'videos/final_audit_state.json',{'pid':os.getpid(),'status':status,
        'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra})


def main():
    os.chdir(ROOT);last_log=0
    while True:
        state=json.loads((ROOT/'videos/queue_state.json').read_text())
        if state['status']=='failed':
            raise RuntimeError('Video export queue failed; inspect logs/video_export_queue.log')
        if state['status']=='complete':
            index=json.loads((ROOT/'videos/all_receipts.json').read_text())
            if index['complete']:
                break
        pid=state['pid']
        if not Path(f'/proc/{pid}').exists():
            raise RuntimeError('Video export controller stopped before completion')
        save_state('waiting_for_video_exports',export_queue_pid=pid)
        if time.monotonic()-last_log>=60:
            print(json.dumps({'status':'waiting_for_video_exports','queue_pid':pid,
                'completed_sequence_jobs':sum(j['status']=='complete' for j in state['jobs'])}),flush=True)
            last_log=time.monotonic()
        time.sleep(10)
    # Export status complete means there are no encoder workers left, so this
    # single CPU decoder audit preserves the two-worker resource constraint.
    save_state('auditing_long_video_panels')
    with (ROOT/'logs/video_panel_audit_long.log').open('w') as log:
        subprocess.run([str(ROOT/'run.sh'),'scripts/audit_video_panels.py','--dataset','long_v1'],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    expected_counts={'val_v1':2*len(read_groups(ROOT/'audit/data_val_matched_frames.jsonl')),
                     'long_v1':2*len(read_groups(ROOT/'audit/data_long_v1_frames.jsonl'))}
    verified={}
    for dataset,expected in expected_counts.items():
        panel_path=ROOT/'videos'/f'panel_content_audit_{dataset}.json'
        panel=json.loads(panel_path.read_text())
        if not panel['passed'] or panel['count']!=expected:
            raise ValueError(f'Panel audit coverage incomplete: {dataset}')
        by_video={entry['video']:entry for entry in panel['videos']}
        selected=[r for r in index['videos'] if r['dataset']==dataset]
        if len(selected)!=expected or len(by_video)!=expected:
            raise ValueError(f'Video coverage differs from expected {expected}: {dataset}')
        for receipt in selected:
            result=by_video.get(receipt['file'])
            if result is None or not result['passed'] or result['video_sha256']!=sha256_file(receipt['file']):
                raise ValueError(f'Missing/changed decoded panel evidence: {receipt["file"]}')
        verified[dataset]={'videos':expected,'panel_audit_sha256':sha256_file(panel_path),
            'maximum_panel_rgb_mae_uint8':max(r['maximum_panel_rgb_mae_uint8'] for r in panel['videos']),
            'maximum_timestamp_error_seconds':max(r['maximum_timestamp_error_seconds'] for r in selected)}
    result={'complete':True,'video_count':sum(expected_counts.values()),'datasets':verified,
        'aggregate_receipt_sha256':sha256_file(ROOT/'videos/all_receipts.json'),
        'timestamp_validation':'all decoded frames; 1ms timebase, maximum error <=1.5ms',
        'panel_validation':'every panel at first/middle/last exposure and final duplicate; RGB MAE <=10/255',
        'finalizer_sha256':sha256_file(__file__)}
    atomic_json(ROOT/'videos/verification.json',result)
    readme=ROOT/'videos/README.md'
    note='\n\n全部视频已通过逐帧时间与曝光身份验证。所有面板另在首帧、中间帧、末曝光和结束标记抽帧解码后与源PNG对照；此为抽样内容核验，不宣称每一帧都做了像素对照。详见 [最终验证回执](verification.json)、[val面板核验](panel_content_audit_val_v1.json) 和 [long面板核验](panel_content_audit_long_v1.json)。\n'
    if '[最终验证回执](verification.json)' not in readme.read_text():
        with readme.open('a') as handle:
            handle.write(note)
    save_state('complete',verification=str(ROOT/'videos/verification.json'),video_count=result['video_count'])
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        save_state('failed',error=str(error))
        raise
