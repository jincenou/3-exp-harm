"""Read-only release audit; concurrent image I/O and frozen scene splits."""
import asyncio
import collections
import hashlib
import io
import json
import faulthandler
import signal
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
Image.init()
faulthandler.register(signal.SIGUSR1)

ROOT = Path('/mnt/ojc/workplace2/dh_moe')
DATA = Path('/mnt/ojc/workplace2/dataset')

def readlines(path):
    return list(map(json.loads, path.read_text().splitlines()))

def save(name, value):
    (ROOT/'audit'/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def summary(rows):
    counts=collections.Counter(x['sample_data_token'] for x in rows)
    return dict(records=len(rows), scenes=len({x['scene'] for x in rows}),
                scene_pairs=dict(collections.Counter(x['scene'] for x in rows)),
                cameras=dict(collections.Counter(x['camera'] for x in rows)),
                edited=sum(x['edited'] for x in rows), unedited=sum(not x['edited'] for x in rows),
                unique_physical_targets=len(counts), target_variant_histogram=dict(collections.Counter(counts.values())),
                unique_target_hashes=len({x['files']['gt']['sha256'] for x in rows}))

def inspect_row(root,row):
    result=dict(id=row['exposure_id'],errors=[])
    for role in ('input','gt','target','mask'):
        try:
            content=(root/row['files'][role]['path']).read_bytes()
            if hashlib.sha256(content).hexdigest()!=row['files'][role]['sha256']:
                result['errors'].append(role+':checksum')
            with Image.open(io.BytesIO(content)) as im:
                im.load()
                if im.size!=(1600,900):result['errors'].append(role+':size')
                if role=='mask':
                    result['bbox']=im.convert('L').getbbox()
                    result['edited_pixels']=int(np.count_nonzero(np.asarray(im)))
                if role=='gt':result['mean_luminance']=float(np.asarray(im).mean())
        except Exception as exc:
            result['errors'].append(role+':'+str(exc))
    return result

async def main():
    new=(DATA/'new/current').resolve();old=(DATA/'old/current').resolve()
    n=readlines(new/'metadata/exposures.jsonl');o=readlines(old/'metadata/exposures.jsonl')
    groups=readlines(new/'metadata/groups.jsonl')
    fresh={x['group_id'] for x in readlines(DATA/'new/indexes/frames.jsonl')}
    selected_groups=[g for g in groups if g['group_id'] in fresh]
    assert all(g['supervision']['primary']=='gt' and len(g['members'])>=2 and all(m['kind']=='rigid' for m in g['members'].values()) for g in selected_groups)
    ids={v['exposure_id'] for g in selected_groups for v in g['views']}
    selected=[r for r in n if r['exposure_id'] in ids]
    scenes=sorted({r['scene'] for r in selected if r['split']=='train'}, key=lambda x:hashlib.sha256(('dh_moe_42:'+x).encode()).hexdigest())
    validation=set(scenes[:4])
    report=dict(new=summary(n),old=summary(o),selected=summary(selected),selected_release=str(new),
        selection='Current production, fresh 2793 groups only; no historical or human pairs',
        new_old_scene_overlap=sorted({r['scene'] for r in n}&{r['scene'] for r in o}),
        supervision='input -> gt (original physical exposure RGB); target is unedited reconstruction',
        splits={},visual_semantic_mismatch_count='unknown until sampled review; full population not manually certified',
        reconstruction_defect_labels='unknown',combined_defect_labels='unknown')
    for split in ('train','val','test'):
        subset=[r for r in selected if ('test' if r['split']=='val' else 'val' if r['scene'] in validation else 'train')==split]
        report['splits'][split]=summary(subset)
    scene_sets=[set(report['splits'][s]['scene_pairs']) for s in ('train','val','test')]
    assert not (scene_sets[0]&scene_sets[1] or scene_sets[0]&scene_sets[2] or scene_sets[1]&scene_sets[2])
    report['cross_split_scene_leaks']=0
    windows=readlines(DATA/'new/indexes/windows.jsonl')
    report['temporal']=dict(windows=len(windows),length_histogram=dict(collections.Counter(w['length'] for w in windows)),
        six_camera_windows_with_four_history=sum(w['length']>=5 for w in windows),
        full_history_current_camera_frames=sum(max(w['length']-4,0)*6 for w in windows),
        camera_intervals_us=dict(collections.Counter(t for w in windows for ts in w['camera_time_gaps_us'].values() for t in ts)))
    save('inventory.json',report)
    semaphore=asyncio.Semaphore(12)
    done=0
    async def check(row):
        nonlocal done
        async with semaphore:
            result=await asyncio.to_thread(inspect_row,new,row)
            done+=1
            if done%1000==0:print(json.dumps(dict(checked=done,total=len(selected))),flush=True)
            return result
    checks=await asyncio.gather(*map(check,selected))
    errors=[x for x in checks if x['errors']]
    save('file_checks.json',checks)
    report['checked_pairs']=len(checks);report['unreadable_or_hash_mismatch_pairs']=len(errors)
    save('inventory.json',report)
    assert not errors, errors[:3]
    byid={r['exposure_id']:r for r in selected};bycheck={r['id']:r for r in checks}
    pairs=[]
    for row in selected:
        item=dict(row)
        item['release_split']=row['split']
        item['split']='test' if row['split']=='val' else 'val' if row['scene'] in validation else 'train'
        item['paths']={role:str(new/meta['path']) for role,meta in row['files'].items()}
        item['bbox']=bycheck[row['exposure_id']]['bbox']
        pairs.append(item)
    for split in ('train','val','test'):
        path=ROOT/'audit'/f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in pairs if r['split']==split))
    sets=[{r['files']['gt']['sha256'] for r in pairs if r['split']==s} for s in ('train','val','test')]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    report['cross_split_target_hash_leaks']=0
    # Fixed visual selection includes each scene, all cameras across the set,
    # large/small inserted assets, darkest examples, and unedited views.
    previews=[]
    for scene in sorted({r['scene'] for r in selected}):
        rows=[r for r in selected if r['scene']==scene]
        edited=[r for r in rows if r['edited']]
        previews.append(max(edited,key=lambda r:bycheck[r['exposure_id']]['edited_pixels']))
    previews+=sorted(selected,key=lambda r:bycheck[r['exposure_id']]['mean_luminance'])[:4]
    previews+=sorted([r for r in selected if not r['edited']],key=lambda r:r['exposure_id'])[:4]
    save('visual_ids.json',[r['exposure_id'] for r in previews])
    for start in range(0,len(previews),6):
        sheet=Image.new('RGB',(1200,6*250),'white');draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(previews[start:start+6]):
            draw.text((4,i*250),row['scene']+' '+row['camera']+' '+row['exposure_id'][:10],fill='black')
            for col,role in enumerate(('input','target','gt')):
                im=Image.open(new/row['files'][role]['path']).convert('RGB').resize((400,225))
                sheet.paste(im,(col*400,i*250+25));draw.text((col*400+5,i*250+12),role,fill='black')
        sheet.save(ROOT/'visuals'/f'audit_{start//6:02}.jpg')
    # Independently match a real record to the original sensor JPEG.
    g=selected_groups[0];r=g['views'][0]
    member=next(iter(g['members'].values()));plan=json.loads((new/member['plan']).read_text())
    source=next(x for x in plan['rows'] if x['sample_data_token']==r['sample_data_token'])
    a=np.asarray(Image.open(source['source']).convert('RGB'));b=np.asarray(Image.open(new/r['files']['gt']['path']).convert('RGB'))
    assert np.array_equal(a,b)
    save('trace.json',dict(pair=r,group_id=g['group_id'],member=member,source=source,sensor_gt_exact=True,
         loss_path='Pairs.__getitem__ paths[gt] -> float RGB /127.5 -1 -> target -> MSE + 0.3 LPIPS'))
    report['manifest_sha256']={s:hashlib.sha256((ROOT/'audit'/f'{s}.jsonl').read_bytes()).hexdigest() for s in ('train','val','test')}
    save('inventory.json',report)
    print(json.dumps(report,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=='__main__':asyncio.run(main())
