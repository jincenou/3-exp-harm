"""Deterministic, log-balanced input sheets for reviewing a frozen partition."""
from collections import defaultdict
import hashlib
import json
import argparse
from pathlib import Path
from PIL import Image, ImageDraw

ROOT=Path('/mnt/ojc/workplace2/dh_scene')
OUT=ROOT/'features/selection/review'

def read(path):
    return list(map(json.loads,path.read_text().splitlines()))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--selection',default=str(ROOT/'features/selection'))
    args=parser.parse_args()
    selection=Path(args.selection);out=selection/'review'
    out.mkdir(parents=True,exist_ok=True)
    chosen=[]
    for split in ('train','val'):
        rows={r['id']:r for r in read(ROOT/f'data/{split}.jsonl')}
        assignments=read(selection/f'{split}_assignments.jsonl')
        groups=sorted({a['group'] for a in assignments})
        for group in groups:
            by_log=defaultdict(list)
            for item in assignments:
                if item['group']==group:by_log[item['log']].append(rows[item['id']])
            logs=sorted(by_log)
            for log in logs:by_log[log].sort(key=lambda row:hashlib.sha256(('42:'+row['id']).encode()).hexdigest())
            selected=[]
            for offset in range(12):
                log=logs[offset%len(logs)];rank=offset//len(logs)
                if rank<len(by_log[log]):selected.append(by_log[log][rank])
            sheet=Image.new('RGB',(4*400,3*260),(240,240,240));draw=ImageDraw.Draw(sheet)
            for i,row in enumerate(selected):
                x=(i%4)*400;y=(i//4)*260
                with Image.open(row['input']) as image:
                    image=image.convert('RGB').resize((400,225),Image.Resampling.LANCZOS)
                    sheet.paste(image,(x,y+35))
                draw.text((x+3,y+2),f'{split} G{group} {row["scene"]} {row["camera"]}',fill=(0,0,0))
                draw.text((x+3,y+18),f'{row["id"][:12]} log={row["log"][:8]}',fill=(0,0,0))
                chosen.append({'split':split,'group':group,'id':row['id'],'log':row['log'],'scene':row['scene'],'camera':row['camera'],'input':row['input']})
            sheet.save(out/f'{split}_g{group}.jpg',quality=95)
    (out/'samples.json').write_text(json.dumps(chosen,indent=2)+'\n')
    print(json.dumps({'samples':len(chosen),'sheets':len(list(out.glob('*.jpg')))}))

if __name__=='__main__':main()
