"""Apply only the frozen plan after rechecking identities. Keep a deletion journal."""
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil

BASE = Path('/mnt/ojc/workplace2')
HERE = Path(__file__).parent
plan = json.loads((HERE/'plan.json').read_text())
rows = [json.loads(x) for x in gzip.open(HERE/'planned_deletions.jsonl.gz','rt')]
assert not (HERE/'deletion_complete.json').exists(), 'Cleanup already completed'
allowed = set(json.loads((HERE/'before_inventory.json').read_text())['scope'])

def check(row):
    p = BASE/row['path']
    assert Path(row['path']).parts[0] in allowed
    assert not p.is_symlink() and p.is_file(), p
    assert p.resolve().is_relative_to(BASE), p
    st = p.stat()
    for key,actual in [('size',st.st_size),('mtime_ns',st.st_mtime_ns),('inode',st.st_ino),('device',st.st_dev)]:
        assert actual == row[key], (p,key,'changed since inventory')
    return p

# Finish hashing the complete allowlist before any destructive step.
for row in rows:
    p = check(row)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    row['sha256']=h.hexdigest()
with gzip.open(HERE/'deleted_files_sha256.jsonl.gz','wt') as f:
    for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')

disk_before = shutil.disk_usage(BASE)
deleted = 0
with (HERE/'deletion_journal.jsonl').open('w') as log:
    for row in rows:
        p=check(row)
        p.unlink()
        deleted+=1
        log.write(json.dumps({'path':row['path'],'deleted':True},ensure_ascii=False)+'\n')
        if deleted % 100 == 0: log.flush()

# Remove only empty directories underneath explicit rules; never traverse links.
removed_dirs=[]
for relative in sorted(plan['rules'], key=len, reverse=True):
    root=BASE/relative
    if root.is_dir() and not root.is_symlink():
        for current, children, files in os.walk(root,topdown=False,followlinks=False):
            p=Path(current)
            try:
                p.rmdir()
                removed_dirs.append(str(p.relative_to(BASE)))
            except OSError:
                pass
disk_after=shutil.disk_usage(BASE)
receipt={'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'deleted_files':deleted,'deleted_dirs':removed_dirs,
         'deleted_logical_bytes':sum(r['size'] for r in rows),
         'estimated_freed_blocks':plan['estimated_freed_blocks'],
         'free_before':disk_before.free,'free_after':disk_after.free,
         'observed_free_change':disk_after.free-disk_before.free,
         'zip_count':sum(r['path'].endswith('.zip') for r in rows),
         'note':'Original scientific receipts are historical records; explicit cleanup supersedes their former package availability.'}
(HERE/'deletion_complete.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='deleted_dirs'},ensure_ascii=False))
