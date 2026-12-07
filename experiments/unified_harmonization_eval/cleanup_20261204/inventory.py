"""Read-only, no-symlink-follow inventory for the three experiment lines."""
import collections
import gzip
import json
import os
import pathlib
import shutil
import sys
import time

BASE = pathlib.Path('/mnt/ojc/workplace2')
HERE = pathlib.Path(__file__).parent
NAMES = ['dh_tau', 'dh_quality_shift', 'dh_scene_tau', 'dh_moe', 'dh_scene',
         'dh_moe_research', 'dh_scene_research', 'dh_history_rollout',
         'dh_unified_eval', 'unified_harmonization_eval']
phase = sys.argv[1] if len(sys.argv) > 1 else 'before'
dirs = collections.defaultdict(lambda: {'files': 0, 'bytes': 0, 'blocks': 0})
special, errors, links = [], [], []
seen = set()
totals = {'unique_bytes': 0, 'unique_blocks': 0, 'regular_files': 0}
start = time.time()
with gzip.open(HERE / f'{phase}_files.jsonl.gz', 'wt', encoding='utf-8') as out:
    for name in NAMES:
        root = BASE / name
        if not root.exists():
            continue
        for current, children, files in os.walk(root, followlinks=False):
            children[:] = [x for x in children if pathlib.Path(current, x) != HERE]
            for fn in children + files:
                p = pathlib.Path(current, fn)
                try:
                    st = p.lstat()
                    if p.is_symlink():
                        links.append({'path': str(p), 'target': os.readlink(p), 'exists': p.exists()})
                        continue
                    if p.is_dir():
                        continue
                    rel = p.relative_to(BASE)
                    record = {'path': str(rel), 'size': st.st_size, 'blocks': st.st_blocks * 512,
                              'mtime_ns': st.st_mtime_ns, 'device': st.st_dev, 'inode': st.st_ino,
                              'nlink': st.st_nlink}
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
                    totals['regular_files'] += 1
                    key = (st.st_dev, st.st_ino)
                    if key not in seen:
                        seen.add(key)
                        totals['unique_bytes'] += st.st_size
                        totals['unique_blocks'] += st.st_blocks * 512
                    for parent in rel.parents:
                        if str(parent) == '.':
                            break
                        d = dirs[str(parent)]
                        d['files'] += 1
                        d['bytes'] += st.st_size
                        d['blocks'] += st.st_blocks * 512
                    if p.suffix.lower() in {'.zip', '.tar', '.gz', '.tgz', '.pt', '.pth', '.safetensors'} or st.st_size > 100_000_000:
                        special.append(record)
                except OSError as exc:
                    errors.append({'path': str(p), 'error': str(exc)})
disk = shutil.disk_usage(BASE)
summary = {'phase': phase, 'unix_time': time.time(), 'elapsed_seconds': time.time()-start,
           'scope': NAMES, 'totals': totals, 'disk': dict(zip(['total','used','free'], disk)),
           'directories': dict(dirs), 'special_files': special, 'symlinks': links, 'errors': errors}
(HERE / f'{phase}_inventory.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({k: summary[k] for k in ['phase','elapsed_seconds','totals','disk','errors']}, ensure_ascii=False))
for key, val in sorted(dirs.items(), key=lambda kv: -kv[1]['blocks']):
    if len(pathlib.Path(key).parts) <= 2:
        print(f"{val['blocks']/2**30:8.3f} GiB {val['files']:8d} files {key}")
