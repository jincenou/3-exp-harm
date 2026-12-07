"""Background source/checkpoint acquisition, independent of GPU training."""
import asyncio
import json
import shutil
import time
from pathlib import Path
from .prepare import RUN,save

async def execute(key,args):
    with (RUN/'logs'/f'external_{key}.log').open('a') as log:
        p=await asyncio.create_subprocess_exec(*args,stdout=log,stderr=asyncio.subprocess.STDOUT)
        result=await p.wait()
    return {'key':key,'returncode':result,'command':args}

async def main():
    root=RUN/'external';root.mkdir(parents=True,exist_ok=True)
    tasks=[]
    if not (root/'UniRestorer/.git').exists():
        tasks.append(execute('source',['git','clone','--depth','1','https://github.com/mrluin/UniRestorer.git',str(root/'UniRestorer')]))
    if shutil.disk_usage(root).free<16*(1<<30):raise RuntimeError('Insufficient checkpoint download headroom')
    target=root/'unirestorer.zip'
    if not target.exists():
        tasks.append(execute('weights',['curl','--fail','--location','--retry','2','--connect-timeout','30',
             '--max-time','900','--max-filesize',str(8*(1<<30)),'--speed-limit','1024','--speed-time','90',
             '--output',str(target)+'.part',
             'https://drive.usercontent.google.com/download?id=1NNNAZU8PihL6_oe9FJHuU12c0Kg5QDXi&export=download&confirm=t']))
    results=await asyncio.gather(*tasks,return_exceptions=True)
    note={'time_unix':time.time(),'jobs':[str(x) if isinstance(x,BaseException) else x for x in results]}
    part=Path(str(target)+'.part')
    if part.exists():
        with part.open('rb') as f:magic=f.read(4)
        note.update(download_bytes=part.stat().st_size,magic_hex=magic.hex())
        if magic==b'PK\x03\x04' and any(isinstance(x,dict) and x['key']=='weights' and x['returncode']==0 for x in results):
            part.rename(target);note['weights_status']='archive_downloaded_not_yet_loaded'
        else:note['weights_status']='download_not_verified'
    (root/'acquisition.json').write_text(json.dumps(note,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(note,ensure_ascii=False),flush=True)

if __name__=='__main__':asyncio.run(main())
