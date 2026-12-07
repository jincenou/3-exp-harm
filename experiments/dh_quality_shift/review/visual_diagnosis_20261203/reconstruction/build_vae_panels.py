from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import hashlib,json
r=Path('/mnt/ojc/workplace2/dh_quality_shift');vroot=r/'review/visual_diagnosis_20261203/vae_control';out=r/'review/visual_diagnosis_20261203/reconstruction'
receipt=json.loads((vroot/'receipt.json').read_text());cases=json.loads((r/'audit/visual_cases.json').read_text())['cases'];font=ImageFont.truetype('/mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1/runtime/sysroot/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
figures=[]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for i,name,ver,roi,scale in [(1,'A01_5k','5k',(370,270,730,560),1),(3,'A03_production','production',(585,40,795,425),2)]:
 item=cases[i-1]['records'][ver];src=item['source'];cols=[]
 for label,role in [('Input','input'),('VAE only','input')]:
  if label=='Input':
   assert sha(src[role])==src[role+'_sha256'];im=Image.open(src[role]).convert('RGB').resize((1024,576),Image.Resampling.LANCZOS)
  else:
   rr=next(x for x in receipt['results'] if x['name']==name and x['role']==role);assert sha(rr['file'])==rr['sha256'];im=Image.open(rr['file']).convert('RGB')
  cols.append((label,im))
 for tau in [175,250,350]:
  p=r/f'reports/visual_cases/{i:02}_{ver}_tau{tau}.png';im=Image.open(p).convert('RGB');c=next(x for x in item['candidates'] if x['tau']==tau)
  assert hashlib.sha256(im.tobytes()).hexdigest()==c['prediction_rgb_sha256'];cols.append((f'DH {tau}',im))
 im=Image.open(src['gt']).convert('RGB').resize((1024,576),Image.Resampling.LANCZOS);cols.append(('GT',im));rr=next(x for x in receipt['results'] if x['name']==name and x['role']=='gt');assert sha(rr['file'])==rr['sha256'];cols.append(('GT via VAE',Image.open(rr['file']).convert('RGB')))
 w=(roi[2]-roi[0])*scale;h=(roi[3]-roi[1])*scale;canvas=Image.new('RGB',(7*w+80,h+60),'white');draw=ImageDraw.Draw(canvas)
 for col,(label,im) in enumerate(cols):
  x=10+col*(w+10);draw.text((x,8),label,font=font,fill='black');canvas.paste(im.crop(roi).resize((w,h),Image.Resampling.NEAREST),(x,40))
 p=out/f'vae_{name}.png';canvas.save(p)
 figures.append({'file':str(p),'sha256':sha(p),'case_id':item['key'],'version':ver,'crop_xyxy':roi,'source_size':[1024,576],'display_scale':scale,'display_interpolation':'NEAREST','columns':[c[0] for c in cols]})
(out/'vae_panels_receipt.json').write_text(json.dumps({'vae_receipt_sha256':sha(vroot/'receipt.json'),'figures':figures},ensure_ascii=False,indent=2)+'\n')
print('\n'.join(x['file'] for x in figures))
