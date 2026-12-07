"""Concurrent read-only SHA validation of all actual input/GT/mask files."""
import asyncio
import collections
import json
from .prepare import RUN,sha

async def main():
    sources={}
    for split in ['train','val','test','night']:
        rows=list(map(json.loads,(RUN/f'data/{split}.jsonl').open()))
        for row in rows:
            for role in ['input','gt','mask']:
                path=row[role];expected=row['files'][role]['sha256']
                if path in sources and sources[path]!=expected:raise RuntimeError('Conflicting source identity')
                sources[path]=expected
    queue=asyncio.Queue()
    for item in sources.items():queue.put_nowait(item)
    counts=[0]*8
    async def worker(i):
        while not queue.empty():
            path,expected=queue.get_nowait();actual=await asyncio.to_thread(sha,path)
            if actual!=expected:raise RuntimeError('Source file changed: '+path)
            counts[i]+=1
    await asyncio.gather(*(worker(i) for i in range(8)))
    result={'status':'passed','files':sum(counts),'input_gt_mask_current_bytes_verified':True,'protocol_sha256':sha(RUN/'protocol.json')}
    (RUN/'audit/data_files.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':asyncio.run(main())
