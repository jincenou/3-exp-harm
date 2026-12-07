from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path('/mnt/ojc/workplace2/dh_history_rollout'); O=Path(__file__).resolve().parent
font=ImageFont.truetype('/mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1/runtime/sysroot/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',21)
rows=[json.loads(s) for s in (R/'audit/data_long_v1_frames.jsonl').open()]
rows={(r['scene'],r['reconstruction_step'],r['edit_mode'],r['frame_index']):r for r in rows}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
configs=[]
for step in [5000,30000]:
 for scene,frame,name,box in [('scene-0637',117,'wet_road',(650,520,1130,820)),('scene-0637',234,'intersection',(500,430,980,730)),('scene-0637',234,'windows',(0,80,480,380)),('scene-1081',117,'road_patch',(550,500,1030,800)),('scene-1081',117,'vegetation',(1100,400,1580,700)),('scene-1081',234,'car_shadow',(440,580,920,880)),('scene-1081',234,'road_texture',(30,500,510,800))]:
  configs.append((scene,step,frame,name,box))
receipt=[]
for scene,step,frame,name,box in configs:
 r=rows[scene,step,'multi',frame]
 base=R/'runs/long_v1'/r['sequence_id']/f'step{step}'/'multi'
 sources={}
 for method in ['A0','A1','A3']:
  pred=next(json.loads(s) for s in (base/method/'predictions.jsonl').open() if json.loads(s)['frame_index']==frame)
  assert sha(pred['output_path'])==pred['output_sha256']
  sources[method]={'path':pred['output_path'],'sha256':pred['output_sha256']}
 for method in ['input','gt']:
  assert sha(r['paths'][method])==r['file_sha256'][method]
  sources[method]={'path':r['paths'][method],'sha256':r['file_sha256'][method]}
 imgs={k:Image.open(v['path']).convert('RGB') for k,v in sources.items()}
 imgs['resize']=imgs['input'].resize((1024,576),Image.Resampling.BILINEAR).resize((1600,900),Image.Resampling.BICUBIC)
 labels=[('input','原输入'),('resize','仅缩放往返'),('gt','真实图像 GT'),('A0','A0 无历史'),('A1','A1 真实历史'),('A3','A3 自身历史')]
 canvas=Image.new('RGB',(1472,740),'white');d=ImageDraw.Draw(canvas)
 d.text((12,8),f'{scene} · {step//1000}k · frame {frame} · {name}',font=font,fill='black')
 stats={}
 for i,(m,l) in enumerate(labels):
  x=8+(i%3)*488;y=66+(i//3)*334
  crop=imgs[m].crop(box);canvas.paste(crop,(x,y));d.text((x,y-26),l,font=font,fill='black')
  a=np.asarray(crop,dtype=np.float64)/255
  lum=a@np.array([.2126,.7152,.0722])
  grad=(np.abs(np.diff(lum,axis=0)).mean()+np.abs(np.diff(lum,axis=1)).mean())/2
  stats[m]={'mean_luminance':float(lum.mean()),'mean_gradient':float(grad)}
 d.text((12,710),f'原图坐标 {box} · 1:1 裁剪',font=font,fill='#555555')
 target=O/f'{scene}_{step}_{frame}_{name}.png';canvas.save(target)
 receipt.append({'scene':scene,'step':step,'frame_index':frame,'sample_data_token':r['sample_data_token'],'name':name,'roi_xyxy':box,'sources':sources,'image':target.name,'sha256':sha(target),'stats':stats})
(O/'evidence_receipt.json').write_text(json.dumps({'selection':'Fixed midpoint and last exposures; ROIs selected after viewing whole images, qualitative diagnostic only','resize_control':'input -> 1024x576 BILINEAR -> 1600x900 BICUBIC, no model','panel_order':['input','resize','gt','A0','A1','A3'],'samples':receipt},ensure_ascii=False,indent=2))
print(f'created {len(receipt)} crops')
