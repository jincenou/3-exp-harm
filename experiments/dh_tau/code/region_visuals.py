"""Fixed-location asset/context and excluded-edit-support crop contact sheets."""
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps

ROOT=Path('/mnt/ojc/workplace2/dh_tau');GRID=[50,100,175,250,350,500,750]
rows=list(csv.DictReader((ROOT/'reports/regions/paired_region_preferences.csv').open()))
metadata={r['exposure_id']:r for r in map(json.loads,(ROOT/'audit/test.jsonl').read_text().splitlines())}
valid=[r for r in rows if r['both_regions']=='True']
assert valid
chosen=[]
for scene in sorted({r['scene'] for r in valid}):
    chosen.append(('fixed_hash_'+scene,min((r for r in valid if r['scene']==scene),key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())))
chosen.extend(('largest_cross_use_loss',r) for r in sorted(valid,key=lambda r:-(float(r['asset_regret_using_background_tau'])+float(r['background_regret_using_asset_tau'])))[:2])
chosen.extend(('nearly_same_preference',r) for r in sorted(valid,key=lambda r:float(r['asset_regret_using_background_tau'])+float(r['background_regret_using_asset_tau']))[:2])
dest=ROOT/'reports/regions/visuals';dest.mkdir(parents=True,exist_ok=True);index=[]
for reason,r in chosen:
    sid=r['id'];m=metadata[sid]
    detail=json.loads((ROOT/f'runs/region_diagnostics/rows/{sid}.json').read_text())
    asset,bg=detail['asset_box'],detail['background_box']
    paths=[('input',m['paths']['input'])]+[(f'tau={t}',ROOT/f'runs/single/test/tau_{t}/images/{sid}.png') for t in GRID]+[('GT',m['paths']['gt'])]
    canvas=Image.new('RGB',(256*9,36+2*220),'white');draw=ImageDraw.Draw(canvas)
    draw.text((5,5),f'{reason} | {m["scene"]} {m["camera"]} | asset tau={r["asset_tau"]}, outside-edit-support tau={r["background_tau"]}',fill='black')
    for col,(label,path) in enumerate(paths):
        with Image.open(path) as original:
            image=original.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS)
        for row,(name,box) in enumerate([('asset context',asset),('outside edit support',bg)]):
            piece=ImageOps.contain(image.crop(box),(250,190),Image.Resampling.LANCZOS)
            x,y=col*256,36+row*220
            canvas.paste(piece,(x+(256-piece.width)//2,y+25+(190-piece.height)//2))
            draw.text((x+3,y+3),f'{label} | {name}',fill='black')
    filename=f'{reason}_{sid}.png';canvas.save(dest/filename)
    index.append(dict(reason=reason,id=sid,scene=m['scene'],camera=m['camera'],file=filename,
                      asset_box=asset,background_box=bg,asset_tau=int(r['asset_tau']),background_tau=int(r['background_tau']),
                      note='GT-reference discrepancy only; generated asset fidelity not certified'))
(dest/'selection.json').write_text(json.dumps(index,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(status='complete',panels=len(index),out=str(dest))))
