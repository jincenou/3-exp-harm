"""Freeze our paired rows, alpha>=128 ROIs and analysis choices before scoring."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import math
import re
import numpy as np
from PIL import Image
from .common import *


def native_mask(item):
    path,expected=item
    data=Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest()==expected,path
    with Image.open(BytesIO(data)) as im:
        size=im.size
        mask=np.asarray(im.convert('L'))>=128
    y,x=np.nonzero(mask)
    box=None if not len(x) else [int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]
    return path,{'box':box,'size':list(size),'sha256':expected,'visible_pixels':len(x)}


def project(box,size):
    if box is None:return None
    x0,y0,x1,y1=box
    dx,dy=.15*(x1-x0),.15*(y1-y0)
    w,h=size
    return [math.floor(max(0,x0-dx)*512/w),math.floor(max(0,y0-dy)*288/h),
            math.ceil(min(w,x1+dx)*512/w),math.ceil(min(h,y1+dy)*288/h)]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    sources={e:WORK/'dh_quality_shift/manifests'/n for e,n in
             [('A','A_all.jsonl'),('B','B_visible.jsonl'),('next50','next50_all.jsonl')]}
    data={e:lines(p) for e,p in sources.items()}
    masks={v['mask']:v['mask_sha256'] for e,rows in data.items() if e!='A' for r in rows for v in r['versions'].values()}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        maskinfo=dict(pool.map(native_mask,masks.items()))
    tag_protocol=read_json(WORK/'dh_scene_tau/audit/protocol.json')
    scenes={x['name']:x for x in read_json(tag_protocol['official_scene_source']['path'])}
    records=[];counts=Counter();main_logs={r['log_token'] for r in data['A']}
    keep=('key','scene','log_token','split','exposure_token','camera','timestamp_us','a_key','edited','prior_semantic_exclusion')
    for experiment,rows in data.items():
        for row in rows:
            boxes={q:maskinfo[v['mask']] for q,v in row['versions'].items()} if experiment!='A' else {}
            valid=bool(boxes) and all(b['box'] is not None for b in boxes.values())
            union=None
            if valid:
                sizes={tuple(b['size']) for b in boxes.values()};assert len(sizes)==1
                bs=[b['box'] for b in boxes.values()]
                union=project([min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)],next(iter(sizes)))
            for quality,version in row['versions'].items():
                record={k:row[k] for k in keep if k in row}
                record.update(experiment=experiment,quality=quality,id=row['key']+'__'+quality,
                              paths={k:version[k] for k in ('input','gt','mask')},
                              sha256={k:version[k+'_sha256'] for k in ('input','gt','mask')},
                              box=project(boxes[quality]['box'],boxes[quality]['size']) if boxes else None,
                              common_box=union,asset_pair_valid=valid,
                              log_independent_of_main34=row['log_token'] not in main_logs,
                              tags=[name for name,rule in tag_protocol['tag_rules'].items()
                                    if re.search(rule['regex'],scenes[row['scene']]['description'],re.I)])
                records.append(record);counts[experiment+'/'+quality]+=1
    order={'val':0,'test':1,'train':2,'external':3}
    records.sort(key=lambda r:(order[r['split']],r['experiment'],r['key'],r['quality']))
    for i,r in enumerate(records):r['index']=i
    text=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records)
    target=RUN/'manifests/records.jsonl'
    if target.exists():assert target.read_text()==text
    else:target.write_text(text)
    assert len(records)==48700
    assert sum(r['asset_pair_valid'] for r in records if r['experiment']=='B')==12900
    assert sum(r['asset_pair_valid'] for r in records if r['experiment']=='next50')==1383
    audit={'sources':{e:{'path':str(p),'sha256':sha(p)} for e,p in sources.items()},'counts':dict(counts),
           'records':len(records),'logical_predictions':len(records)*6,'records_sha256':sha(target),
           'masks_read_and_verified':len(masks),'valid_asset_records':sum(r['asset_pair_valid'] for r in records)}
    save_json(RUN/'audit/data_binding.json',audit)
    save_json(RUN/'manifests/masks.json',maskinfo)
    print(json.dumps(audit,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
