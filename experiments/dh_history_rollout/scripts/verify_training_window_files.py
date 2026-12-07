#!/usr/bin/env python3
"""Fully hash/decode the proposed matched W9 main-pool files; no model or training."""
import collections,concurrent.futures,json,pathlib,time
from audit_data import sha,dump,image_info,read_jsonl
B=pathlib.Path('/mnt/ojc/workplace2');O=B/'dh_history_rollout/audit';segments=read_jsonl(O/'training_W9_segments.jsonl');wanted=collections.defaultdict(set)
for s in segments:
    if s['source']=='new' and s['mode']=='paired_5k30k' and s['scope']=='frozen_train_scenes':
        for r in s['frames']:wanted['new'].add(r['id']);wanted['degraded_5000'].add(r['low_variant_pair_id'])
files={};samples=collections.Counter();roots={}
for name,ids in wanted.items():
    root=(B/('dataset/new/current' if name=='new' else 'dataset/degraded/step5000/current')).resolve();roots[name]=str(root)
    for r in map(json.loads,open(root/'metadata/exposures.jsonl')):
        if r.get('exposure_id',r.get('variant_pair_id')) not in ids:continue
        samples[name]+=1
        for role,f in r['files'].items():
            p=str(root/f['path']);prev=files.setdefault(p,{'sha256':f['sha256'],'roles':[]});assert prev['sha256']==f['sha256'];prev['roles'].append(role)
    assert samples[name]==len(ids)
t=time.monotonic();inodes=collections.defaultdict(list)
for p,m in files.items():
    st=pathlib.Path(p).stat();inodes[(st.st_dev,st.st_ino)].append((p,m))

def check(items):
    path,m=items[0];h=sha(path);assert all(h==x['sha256'] for _,x in items),path;info=image_info(path);assert info['size']==[1600,900],path
    for p,x in items:
        if set(x['roles'])&{'input','target','gt'}:assert info['mode']=='RGB',p
        if 'mask' in x['roles']:assert info['mode']=='L',p
    return pathlib.Path(path).stat().st_size
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:bytesread=sum(pool.map(check,inodes.values()))
r={'status':'passed','candidate_scope':'new paired5k30k W9 frozen_train_scenes','source_roots':roots,'sample_variant_count_by_source':dict(samples),'path_count':len(files),'unique_inodes_fully_hashed_and_decoded':len(inodes),'bytes_hashed':bytesread,'elapsed_seconds':time.monotonic()-t,'W9_index_sha256':sha(O/'training_W9_segments.jsonl'),'source_manifest_sha256':{n:sha(pathlib.Path(p)/'metadata/exposures.jsonl') for n,p in roots.items()},'checks':['All input/target/GT/mask byte hashes match source manifest.','Every referenced image fully decodes at 1600x900; main RGB and mask L modes verified.','Dataset files read only; no images copied or changed.'],'limits':['This preflight certifies file integrity, not every-frame visual realism or model training outcome.','An expanded next50/old training pool needs its own final manifest/file preflight.']};dump(O/'training_W9_files_audit.json',r);d=json.load(open(O/'training_inventory.json'));d['W9_main_image_preflight']=r;dump(O/'training_inventory.json',d);print(json.dumps(r,ensure_ascii=False))
