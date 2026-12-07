"""Rehash and decode every image actually used by common single-frame training."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]/'b_experiment'

def save(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def check(item):
    path,digest=item
    try:
        with open(path,'rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=digest:raise ValueError('SHA256 mismatch')
        with Image.open(path) as im:
            im.load()
            if im.size!=(1600,900) or im.mode!='RGB':raise ValueError(f'Unexpected image {im.size}, {im.mode}')
        return {'path':path,'sha256':actual,'bytes':Path(path).stat().st_size,'status':'passed'}
    except Exception as e:return {'path':path,'status':'failed','error':repr(e)}

def main():
    manifest=ROOT/'data/single_frames.jsonl';rows=[json.loads(l) for l in manifest.open()]
    files={};keys={}
    for r in rows:
        for role in ['input','gt']:
            p=Path(r['paths'][role]);st=p.stat();key=(st.st_dev,st.st_ino)
            expected=r['file_sha256'][role]
            if key in keys and keys[key]!=expected:raise ValueError('Conflicting hashes for one inode')
            keys[key]=expected;files.setdefault(key,(str(p),expected))
    started=time.monotonic();results=[]
    receipt=ROOT/'audit/single_frame_files.json'
    progress=ROOT/'audit/single_frame_files_progress.json'
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(check,files.values()),1):
            results.append(result)
            if i%1000==0:
                d={'pid':os.getpid(),'checked':i,'total':len(files),'elapsed_seconds':time.monotonic()-started,'failed':sum(r['status']!='passed' for r in results)}
                save(progress,d);print(json.dumps(d),flush=True)
    failed=[r for r in results if r['status']!='passed']
    save(receipt,{'status':'passed' if not failed else 'failed','manifest_sha256':hashlib.file_digest(manifest.open('rb'),'sha256').hexdigest(),
        'conditions':len(rows),'unique_files_by_inode':len(files),'path_references':2*len(rows),
        'bytes_rehashed':sum(r.get('bytes',0) for r in results),'seconds':time.monotonic()-started,'failures':failed,
        'scope':'Full SHA256 and RGB 1600x900 decode for all selected S1 input/GT; not exhaustive semantic visual certification.'})
    print(receipt,flush=True)
    if failed:raise RuntimeError(f'{len(failed)} file checks failed')

if __name__=='__main__':main()
