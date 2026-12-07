"""Second GPU4 lane pre-completes descending single-image shards.

Each worker has its own model. The unchanged main coordinator still owns all
phase transitions and validation/test selection. run.sh serializes identical
worker arguments with flock; a repeated worker validates completed rows.
"""
import asyncio
import importlib.util
import json
import time
from pathlib import Path

ROOT=Path('/mnt/ojc/workplace2/dh_tau')
spec=importlib.util.spec_from_file_location('tau_existing_launcher',ROOT/'code/launch.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)

def read(path):return json.loads(path.read_text())

def status(value):
    launcher.save(ROOT/'runs/acceleration.json',dict(time=time.time(),**value))
    print(json.dumps(value),flush=True)

async def wait_for_stage(stage):
    while True:
        current=read(ROOT/'runs/queue.json')['stage']
        if current==stage:return
        if current in ('failed','complete'):
            raise RuntimeError(f'Main coordinator is {current}; extra lane stops')
        await asyncio.sleep(30)

async def main():
    if (ROOT/'audit/idle_only_policy.json').exists():
        raise RuntimeError('Additional GPU-sharing lane disabled by user pause policy; resume with code/launch.py only')
    for split in ('val','test'):
        await wait_for_stage('single_'+split)
        if split=='test':
            assert (ROOT/'audit/selection.json').exists()
        for shard in reversed(range(launcher.SHARDS)):
            name=f'single_{split}_{shard:02d}'
            marker=ROOT/'runs/jobs'/f'{name}.json'
            if marker.exists() and read(marker).get('status') in ('complete','running'):
                continue
            # Recheck stage and available memory immediately before every job.
            while True:
                current=read(ROOT/'runs/queue.json')['stage']
                if current!='single_'+split:break
                resources=await launcher.resources()
                if resources[4]['free_mib']>=26000:break
                status(dict(stage='waiting_memory',split=split,shard=shard,free_mib=resources[4]['free_mib']))
                await asyncio.sleep(30)
            if current!='single_'+split:break
            if marker.exists() and read(marker).get('status') in ('complete','running'):
                continue
            status(dict(stage='running',job=name,gpu=4))
            await launcher.run(name,['code/scan.py','--split',split,'--shard-index',shard,'--shard-count',launcher.SHARDS],4)
        status(dict(stage='phase_finished',split=split))
    status(dict(stage='complete'))

if __name__=='__main__':
    try:asyncio.run(main())
    except Exception as error:
        status(dict(stage='failed',error=str(error)));raise
