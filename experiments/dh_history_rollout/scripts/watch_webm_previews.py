#!/usr/bin/env python3
"""Prioritize 24 val previews, then derive all long previews without GPU use."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from history_protocol import atomic_json,sha256_file


ROOT=Path(__file__).resolve().parents[1]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def state(phase,**extra):
    atomic_json(ROOT/'videos/preview_state.json',{'pid':os.getpid(),'phase':phase,'updated_utc':now(),**extra})


def convert(dataset,expected):
    index=json.loads((ROOT/'videos/all_receipts.json').read_text())
    selected=[r for r in index['videos'] if r['dataset']==dataset]
    if len(selected)!=expected:
        raise ValueError(f'Expected {expected} original {dataset} videos, found {len(selected)}')
    results=[]
    for i,receipt in enumerate(selected):
        source=Path(receipt['file']);seq,step,edit=receipt['key']
        log=ROOT/'logs/webm_preview'/dataset/receipt['kind']/f'{seq}_step{step}_{edit}.log'
        log.parent.mkdir(parents=True,exist_ok=True)
        state('transcoding',dataset=dataset,done=i,total=expected,current_source=str(source))
        with log.open('w') as handle:
            subprocess.run([str(ROOT/'run.sh'),'scripts/make_webm_preview.py','--source',str(source),
                '--receipt',str(source.with_name('receipt.json'))],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,check=True)
        preview=json.loads(source.with_name('preview_receipt.json').read_text())
        if preview['source_mp4_sha256']!=receipt['sha256'] or sha256_file(preview['file'])!=preview['webm_sha256']:
            raise ValueError('Preview receipt checksum mismatch')
        results.append({'dataset':dataset,'kind':receipt['kind'],'key':receipt['key'],**preview})
        atomic_json(ROOT/'videos'/f'preview_receipts_{dataset}.json',{'complete':len(results)==expected,'videos':results})
        print(json.dumps({'dataset':dataset,'complete':len(results),'total':expected,'file':preview['file']}),flush=True)
    return results


def main():
    os.chdir(ROOT)
    with (ROOT/'videos/.preview_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stopped_pid=None
        try:
            # Temporarily hold only our idle export scheduler, not GPU work.
            # This prevents two exporters racing with the prioritized preview.
            while True:
                queue=json.loads((ROOT/'videos/queue_state.json').read_text())
                if queue['status']=='complete':
                    break
                if any(j['status']=='running' for j in queue['jobs']):
                    state('waiting_for_idle_export_scheduler');time.sleep(5);continue
                pid=queue['pid']
                if b'video_export_queue.py' not in Path(f'/proc/{pid}/cmdline').read_bytes():
                    raise RuntimeError('Unexpected export scheduler process identity')
                os.kill(pid,signal.SIGSTOP)
                if Path(f'/proc/{pid}/task/{pid}/children').read_text().strip():
                    os.kill(pid,signal.SIGCONT);time.sleep(5);continue
                stopped_pid=pid;break
            val=convert('val_v1',24)
        finally:
            if stopped_pid is not None and Path(f'/proc/{stopped_pid}').exists():
                os.kill(stopped_pid,signal.SIGCONT)
        state('val_complete_waiting_for_long',val_videos=len(val))
        while True:
            queue=json.loads((ROOT/'videos/queue_state.json').read_text())
            if queue['status']=='failed':
                raise RuntimeError('Original video export queue failed')
            if queue['status']=='complete' and json.loads((ROOT/'videos/all_receipts.json').read_text())['complete']:
                break
            if not Path(f'/proc/{queue["pid"]}').exists():
                raise RuntimeError('Original export scheduler stopped before completion')
            state('val_complete_waiting_for_long',val_videos=len(val),export_queue_pid=queue['pid'])
            time.sleep(10)
        long=convert('long_v1',32)
        result={'complete':True,'video_count':len(val)+len(long),'videos':val+long,
            'originals_unchanged':True,'format':'VP9 WebM','purpose':'second lossy browser preview; scientific metrics use PNG'}
        atomic_json(ROOT/'videos/preview_receipts.json',result)
        with (ROOT/'videos/README.md').open('a') as readme:
            readme.write('\n\n每段视频旁另有 `preview.webm`（VP9）供不支持H.264的浏览器播放；`preview_receipt.json`绑定原MP4 SHA，验证所有PTS和末尾1ms标记，以及首/中/末画面内容。WebM属于二次有损显示预览，科学指标仍来自原PNG。总回执见 [浏览器预览回执](preview_receipts.json)。\n')
        state('complete',videos=len(val)+len(long),receipt=str(ROOT/'videos/preview_receipts.json'))


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        state('failed',error=str(error))
        raise
