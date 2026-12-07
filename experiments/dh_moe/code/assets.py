"""Select largest observed support per inserted instance for heading review."""
import json
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path('/mnt/ojc/workplace2/dh_moe')
DATA=Path('/mnt/ojc/workplace2/dataset/new/current').resolve()
fresh={json.loads(l)['group_id'] for l in (DATA.parent.parent/'indexes/frames.jsonl').read_text().splitlines()}
best={}
for line in (DATA/'metadata/groups.jsonl').open():
    g=json.loads(line)
    if g['group_id'] not in fresh:continue
    a=json.loads((DATA/g['audit']).read_text())
    for view in a['views']:
        for visibility in view['object_visibility']:
            t=visibility['instance_token'];pixels=visibility['visible_pixels']
            if pixels<=best.get(t,dict(pixels=-1))['pixels']:continue
            pair=next(v for v in g['views'] if v['camera']==view['camera'])
            slot=sorted(g['instance_tokens']).index(t)
            mask=g['auxiliary_masks'][view['camera']][f'instance_{slot}_alpha']['path']
            best[t]=dict(scene=g['scene'],token=t,pixels=pixels,pair=pair,mask=str(DATA/mask),asset=visibility['asset_id'])
rows=sorted(best.values(),key=lambda r:(r['scene'],r['token']))
out=ROOT/'visuals/assets';out.mkdir(exist_ok=True)
(out/'index.json').write_text(json.dumps(rows,indent=2)+'\n')
for start in range(0,len(rows),10):
    sheet=Image.new('RGB',(960,10*180),'white');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(rows[start:start+10]):
        box=Image.open(r['mask']).getbbox()
        if box is None:box=(0,0,1600,900)
        x0,y0,x1,y1=box;pad=max(40,(x1-x0)//4,(y1-y0)//4)
        box=(max(0,x0-pad),max(0,y0-pad),min(1600,x1+pad),min(900,y1+pad))
        draw.text((4,i*180),f'{start+i:03} {r["scene"]} {r["token"][:10]} {r["pair"]["camera"]} pixels={r["pixels"]}',fill='black')
        for col,role in enumerate(('input','target','gt')):
            with Image.open(DATA/r['pair']['files'][role]['path']) as image:
                im=image.convert('RGB').crop(box);im.thumbnail((320,155))
                sheet.paste(im,(col*320+(320-im.width)//2,i*180+23))
    sheet.save(out/f'{start//10:02}.jpg',quality=90)
print(json.dumps(dict(instances=len(rows),sheets=(len(rows)+9)//10)))
