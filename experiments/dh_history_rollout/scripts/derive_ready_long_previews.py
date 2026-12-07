#!/usr/bin/env python3
"""Derive the first 16 accepted long previews while the exporter is idle.

The original preview watcher waits for all video exports. Temporarily stopping
our verified idle export scheduler guarantees no competing video encoders; it
is continued in finally, including SIGTERM/SIGINT. No GPU computation is used.
"""
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from history_protocol import atomic_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/'videos/ready_long_preview_state.json'

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def state(phase, **fields): atomic_json(STATE, {'pid':os.getpid(),'updated_utc':now(),'phase':phase,**fields})
def interrupted(sig, frame): raise InterruptedError(f'Received signal {sig}')

def main():
    os.chdir(ROOT)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    stopped = None
    try:
        while True:
            queue = json.loads((ROOT/'videos/queue_state.json').read_text())
            if queue['status'] != 'running':
                raise RuntimeError('Original export queue must still be waiting for later sequences')
            if any(j['status']=='running' for j in queue['jobs']):
                state('waiting_for_idle_exporter');time.sleep(5);continue
            pid = queue['pid']
            cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
            if b'video_export_queue.py' not in cmd:
                raise RuntimeError('Unexpected export scheduler identity')
            os.kill(pid,signal.SIGSTOP)
            stopped = pid
            if Path(f'/proc/{pid}/task/{pid}/children').read_text().strip():
                os.kill(pid,signal.SIGCONT);stopped=None;time.sleep(5);continue
            break
        index=json.loads((ROOT/'videos/all_receipts.json').read_text())
        selected=[r for r in index['videos'] if r['dataset']=='long_v1']
        if len(selected)!=16 or any(not (r['key'][0].startswith('scene-0018_') or r['key'][0].startswith('scene-0103_')) for r in selected):
            raise ValueError('Expected exactly the 16 accepted first-two-sequence long videos')
        results=[]
        for i,receipt in enumerate(selected):
            source=Path(receipt['file'])
            state('converting',done=i,total=16,export_scheduler_paused=stopped,current_source=str(source))
            log=ROOT/'logs/ready_long_previews'/f'{i:02d}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('w') as handle:
                subprocess.run([str(ROOT/'run.sh'),'scripts/make_webm_preview.py','--source',str(source),
                    '--receipt',str(source.with_name('receipt.json'))],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,check=True)
            preview=json.loads(source.with_name('preview_receipt.json').read_text())
            if preview['source_mp4_sha256']!=receipt['sha256'] or sha256_file(source)!=receipt['sha256']:
                raise ValueError('Original source changed during preview conversion')
            if preview['webm_sha256']!=sha256_file(preview['file']):raise ValueError('Preview checksum mismatch')
            results.append({'dataset':'long_v1','kind':receipt['kind'],'key':receipt['key'],**preview})
            atomic_json(ROOT/'videos/ready_long_preview_receipts.json',{'complete_for_first_two_sequences':len(results)==16,
                'complete_for_all_long':False,'videos':results,'source_index_sha256':sha256_file(ROOT/'videos/all_receipts.json')})
        state('complete',done=len(results),total=16,original_mp4_unchanged=True)
    except BaseException as error:
        state('failed',error=repr(error));raise
    finally:
        if stopped is not None and Path(f'/proc/{stopped}').exists():
            os.kill(stopped,signal.SIGCONT)

if __name__=='__main__':main()
