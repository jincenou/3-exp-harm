"""Read-only integrity and exposure audit of the original frozen study members."""
import asyncio
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RUN = BASE / 'runs/rank_20261205'
EXPECTED = {
    'train.jsonl': 'b6f3d48c4476280ff0d09c70cf1966593a02b38b5cccc5ac4543700948142f5e',
    'val.jsonl': '98853bd01232a348479ece5188b78db9fc90a6bd17250e1456827e9632233802',
    'test.jsonl': 'fcc839f9ee6d8329c2024c2f0f71de82ec5749e9bd07b056737dccc3505e05fc',
    'ledger_uniform_02.jsonl': '7c5732cc10677806591a9ddccc24d0c6cfb9535a034c939cd1881d7d694cf657',
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lines(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def write(path, data):
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


async def main():
    started = time.monotonic()
    for name, expected in EXPECTED.items():
        if sha(RUN/'data'/name) != expected:
            raise ValueError('Frozen manifest changed: '+name)
    members = {split: lines(RUN/'data'/f'{split}.jsonl') for split in ('train','val','test')}
    logs = {split: {r['log_token'] for r in rows} for split,rows in members.items()}
    for a,b in (('train','val'),('train','test'),('val','test')):
        if logs[a] & logs[b]:
            raise ValueError('Split log overlap')
    shared = lines(BASE/'runs/shared_moe_512x288_20261205/records.jsonl')
    shared_logs = {r['log_token'] for r in shared}
    if shared_logs & (logs['train'] | logs['val']):
        raise ValueError('Shared continuous test overlaps training/development logs')
    train = {r['pair_id']:r for r in members['train']}
    exposures = Counter(r['exposure_key'] for r in train.values())
    ledger = lines(RUN/'data/ledger_uniform_02.jsonl')
    counts = Counter(r['pair_id'] for r in ledger)
    if len(train)!=12832 or len(ledger)!=25664 or set(counts)!=set(train) or set(counts.values())!={2}:
        raise ValueError('Wrong complete two-pass ledger')
    if Counter(e['epoch'] for e in ledger)!={0:12832,1:12832}:
        raise ValueError('Wrong epoch membership')
    normalization = len(train)/len(exposures)
    for e in ledger:
        r=train[e['pair_id']]
        expected=normalization/exposures[r['exposure_key']]
        if not math.isclose(e['weight'],expected,rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError('Exposure weight changed')
    by_inode={}
    for split,rows in members.items():
        if len({r['pair_id'] for r in rows})!=len(rows):
            raise ValueError('Duplicate pair id')
        for row in rows:
            for role in ('input','gt','mask','target'):
                path=Path(row[role]); stat=path.stat(); identity=(stat.st_dev,stat.st_ino)
                entry=(str(path),row['files'][role]['sha256'],stat.st_size,stat.st_mtime_ns)
                if identity in by_inode and by_inode[identity][1:]!=entry[1:]:
                    raise ValueError('Conflicting identities for a shared source inode')
                by_inode[identity]=entry
    semaphore=asyncio.Semaphore(8)
    done=0
    async def verify(entry):
        nonlocal done
        async with semaphore:
            path,expected,size,mtime=entry
            actual=await asyncio.to_thread(sha,path)
            stat=Path(path).stat()
            if actual!=expected or (stat.st_size,stat.st_mtime_ns)!=(size,mtime):
                raise ValueError('Image identity mismatch: '+path)
            done+=1
            if done%5000==0:print('VERIFIED',done,len(by_inode),flush=True)
    await asyncio.gather(*map(verify,by_inode.values()))
    result={'status':'passed','scope':'All original members; no data edits or expansion',
        'manifest_sha256':EXPECTED,'members':{s:{'pairs':len(rs),'exposures':len({r['sample_data_token'] for r in rs}),
            'scenes':len({r['scene'] for r in rs}),'logs':len(logs[s])} for s,rs in members.items()},
        'supervision':'input to same-exposure real gt; target is reconstruction and excluded from loss',
        'unique_image_inodes_verified':len(by_inode),'image_role_references_verified':4*sum(map(len,members.values())),
        'disjoint_train_val_test_logs':True,'shared_test_disjoint_train_val_logs':True,
        'shared_records':len(shared),'samples':len(ledger),'updates':len(ledger)//8,
        'weight_sum':sum(e['weight'] for e in ledger),'normalization':normalization,
        'seconds':time.monotonic()-started}
    write(RUN/'audit/data.json',result)
    print('DATA_AUDIT_PASSED',json.dumps(result),flush=True)


if __name__=='__main__':
    asyncio.run(main())
