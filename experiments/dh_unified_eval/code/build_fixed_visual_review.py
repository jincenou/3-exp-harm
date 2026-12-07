"""Revisit previously selected failure locations with the new weights."""
import html
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from core_metrics import ROOT,read_rows,save,sha


def main():
    history=ROOT.parent/'dh_history_rollout'
    rows=read_rows(history/'audit/data_long_v1_frames.jsonl')
    cases=[('01_人物_5k','scene-0018',5000,230,[120,380,620,840]),
           ('02_人物_30k','scene-0018',30000,230,[120,380,620,840]),
           ('03_细杆_夜间','scene-1081',30000,117,[1100,400,1580,700]),
           ('04_道路细节','scene-0103',30000,228,[450,500,1050,900]),
           ('05_路面色块_夜间','scene-1081',30000,117,[550,500,1030,800]),
           ('06_阴影_夜间','scene-1081',30000,234,[440,580,920,880])]
    out=ROOT/'exports/训练基线_原问题位置复查';out.mkdir(parents=True,exist_ok=False)
    fontpath=history.parent/'dh_tau/review/20261202_tau_v1/runtime/sysroot/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
    font=ImageFont.truetype(str(fontpath),21);receipts=[]
    for name,scene,step,position,box in cases:
        row=next(r for r in rows if r['scene']==scene and r['reconstruction_step']==step and r['edit_mode']=='multi' and r['frame_index']==position)
        sources=[dict(label=role,path=row['paths'][role],sha256=row['file_sha256'][role]) for role in ['input','gt']]
        for family,label,root in [('official','Official',history),('trained','Trained',history/'trained_baseline')]:
            for branch in ['A0','A3']:
                base=root/'runs/long_v1'/row['sequence_id']/f'step{step}'/'multi'/branch
                record=next(r for r in read_rows(base/'predictions.jsonl') if r['frame_index']==position)
                sources.append(dict(label=label+' '+branch,path=record['output_path'],sha256=record['output_sha256']))
        w,h=box[2]-box[0],box[3]-box[1]
        canvas=Image.new('RGB',(3*(w+12)+12,2*(h+42)+65),'white');draw=ImageDraw.Draw(canvas)
        draw.text((12,8),f'{scene} · {step//1000}k · frame {position}'+(' · 夜间展示' if scene=='scene-1081' else ''),font=font,fill='#222222')
        for i,source in enumerate(sources):
            if sha(source['path'])!=source['sha256']:raise ValueError('Visual source changed')
            with Image.open(source['path']) as image:
                if image.mode!='RGB' or image.size!=(1600,900):raise ValueError('Different source geometry')
                crop=image.crop(box)
            x=12+(i%3)*(w+12);y=45+(i//3)*(h+42)
            draw.text((x,y),source['label'],font=font,fill='#222222');canvas.paste(crop,(x,y+28))
        destination=out/(name+'.png');canvas.save(destination)
        receipts.append(dict(name=name,file=destination.name,scene=scene,step=step,frame_index=position,
            sample_data_token=row['sample_data_token'],crop_xyxy=box,display_scale=1,
            file_sha256=sha(destination),sources=sources))
    document=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原问题位置复查</title><style>body{max-width:1600px;margin:24px auto;padding:16px;background:white;color:#222;font:16px/1.7 -apple-system,sans-serif}img{width:100%;height:auto}section{margin:30px 0}</style><h1>原问题位置复查</h1><p>相同曝光、相同裁剪位置。Official：官方权重；Trained：提供的 model_3000.pkl。A0：无历史；A3：自身历史。点开图片可按原像素查看。</p><p>这些位置沿用此前检查记录，未按新模型结果挑选。夜间只作展示。</p>']
    for r in receipts:
        path=html.escape(r['file'],quote=True)
        document.append(f'<section><h2>{html.escape(r["name"])}</h2><a href="{path}"><img src="{path}"></a></section>')
    (out/'打开查看.html').write_text(''.join(document),encoding='utf-8')
    save(ROOT/'audit/fixed_visual_review_v1.json',dict(status='generated',code_sha256=sha(__file__),
        selection='Reuses six historical case coordinates before interpreting new outputs',cases=receipts))
    print(json.dumps({'status':'generated','cases':len(receipts),'output':str(out)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
