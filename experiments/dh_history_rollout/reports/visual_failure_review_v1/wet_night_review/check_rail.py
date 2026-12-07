from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,hashlib,numpy as np
R=Path('/mnt/ojc/workplace2/dh_history_rollout'); O=Path(__file__).resolve().parent
font=ImageFont.truetype('/mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1/runtime/sysroot/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',21)
rows=[json.loads(s) for s in (R/'audit/data_long_v1_frames.jsonl').open()]
rows={(r['scene'],r['reconstruction_step'],r['edit_mode'],r['frame_index']):r for r in rows}
seq='scene-1081_CAM_FRONT_1542800447912463_1542800467412460';roi=(1100,400,1580,700)
records=[]
def load(r,m):
 if m in ['input','gt']:
  p=r['paths'][m];expected=r['file_sha256'][m]
 else:
  base=R/'runs/long_v1'/seq/f"step{r['reconstruction_step']}"/r['edit_mode']/m
  item=next(json.loads(s) for s in (base/'predictions.jsonl').open() if json.loads(s)['frame_index']==r['frame_index'])
  p=item['output_path'];expected=item['output_sha256']
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==expected
 records.append({'scene':r['scene'],'step':r['reconstruction_step'],'mode':r['edit_mode'],'frame':r['frame_index'],'method':m,'path':p,'sha256':expected})
 return Image.open(p).convert('RGB')
for mode in ['multi','none']:
 for step in [5000,30000]:
  r=rows['scene-1081',step,mode,117]
  canvas=Image.new('RGB',(1472,740),'white');d=ImageDraw.Draw(canvas)
  d.text((12,8),f'scene-1081 · {step//1000}k · frame 117 · {mode}',font=font,fill='black')
  for i,m in enumerate(['input','gt','A0','A1','A2','A3']):
   x=8+i%3*488;y=66+i//3*334;im=load(r,m).crop(roi);canvas.paste(im,(x,y));d.text((x,y-26),m,font=font,fill='black')
  d.text((12,710),f'原图坐标 {roi} · 1:1 裁剪',font=font,fill='#555555')
  canvas.save(O/f'rail_{step}_{mode}_allmethods.png')
# Adjacent frames in same untracked image ROI: explicitly a continuity check, not motion-compensated flicker score.
roi_seq=(1100,500,1580,700)
canvas=Image.new('RGB',(1472,1230),'white');d=ImageDraw.Draw(canvas)
d.text((12,8),'scene-1081 · 30k multi · 原坐标相邻帧',font=font,fill='black')
for j,f in enumerate(range(115,120)):
 r=rows['scene-1081',30000,'multi',f]
 for i,m in enumerate(['input','A0','A3']):
  x=8+i*488;y=66+j*230;canvas.paste(load(r,m).crop(roi_seq),(x,y));d.text((x,y-26),f'{m} · frame {f}',font=font,fill='black')
canvas.save(O/'rail_adjacent_115_119.png')
maskstats=[]
for step in [5000,30000]:
 r=rows['scene-1081',step,'multi',117]
 for name,p in r['paths']['masks'].items():
  a=np.asarray(Image.open(p).crop(roi))
  maskstats.append({'step':step,'mask':name,'fraction_nonzero':float(np.mean(a>0)),'maximum':int(a.max()),'path':p})
(O/'rail_check_receipt.json').write_text(json.dumps({'roi':roi,'adjacent_roi':roi_seq,'sources':records,'mask_overlap':maskstats},ensure_ascii=False,indent=2))
print(json.dumps(maskstats,ensure_ascii=False))
