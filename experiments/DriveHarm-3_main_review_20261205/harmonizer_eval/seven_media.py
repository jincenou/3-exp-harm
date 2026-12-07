"""White-background aligned comparisons; source metrics remain on lossless originals."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from PIL import Image, ImageDraw, ImageFont
from .common import ROOT, lines, sha, save_json
from .seven_metrics import RUN, OUT
from .seven_worker import pixels

FFMPEG=Path('/mnt/ojc/miniconda3/envs/splatad/bin/ffmpeg')
FONT=Path('/mnt/ojc/miniconda3/envs/splatad/lib/python3.10/site-packages/cv2/qt/fonts/DejaVuSans.ttf')
MEDIA=RUN/'media'
HISTORY=[('Input','Input'),('official_A0','Original A0'),('trained3000_A0','Fine-tuned A0'),
         ('GT','Real GT'),('official_A3','Original A3'),('trained3000_A3','Fine-tuned A3')]
OTHERS=[('Input','Input'),('rankstudy_U','U'),('rankstudy_static','Static'),('GT','Real GT'),
        ('rankstudy_strength','Strength'),('rankstudy_rank','Rank'),('moe_B1','MoE B1'),('moe_B2','MoE B2'),('moe_B3','MoE B3')]


def panel(row,choices):
    width=1576;height=44+(len(choices)//3)*328
    canvas=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype(str(FONT),20);small=ImageFont.truetype(str(FONT),18)
    draw.text((12,10),f"{row['scene']}  {row['quality']}  |  frame {row['frame_index']}",fill='#333333',font=small)
    for k,(method,label) in enumerate(choices):
        x=12+(k%3)*524;y=44+(k//3)*328
        draw.text((x,y),label,fill='#222222',font=font)
        canvas.paste(pixels(row,method),(x,y+28))
    return canvas


def make_video(job):
    name,rows,choices=job;target=MEDIA/(name+'.mp4');manifest=MEDIA/(name+'.json')
    identity={'records':[r['id'] for r in rows],'timestamps_us':[r['timestamp_us'] for r in rows],'choices':choices,
        'manifest_sha256':sha(OUT/'evaluation_manifest.jsonl'),'source_sha256':sha(Path(__file__)),
        'codec':'libx264 yuv420p crf17; variable timestamps; visual-only compression, not metric inputs'}
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['identity']==json.loads(json.dumps(identity)) and sha(target)==old['sha256']:return old
    with tempfile.TemporaryDirectory(prefix='media_',dir=RUN/'tmp') as temporary:
        directory=Path(temporary);entries=[]
        for i,row in enumerate(rows):
            frame=panel(row,choices);filename=f'{i:06d}.png';frame.save(directory/filename,compress_level=1)
            if i in (0,len(rows)//2,len(rows)-1):frame.save(MEDIA/f'{name}_frame{row["frame_index"]:06d}.png')
            dt=(rows[i+1]['timestamp_us']-row['timestamp_us'])/1e6 if i+1<len(rows) else (rows[-1]['timestamp_us']-rows[-2]['timestamp_us'])/1e6
            entries += [f"file '{filename}'",'option framerate 1000',f'duration {dt:.6f}']
        # Repeat only the last frame to set final-frame duration in concat demuxer.
        entries += [f"file '{len(rows)-1:06d}.png'",'option framerate 1000']
        listing=directory/'frames.txt';listing.write_text('\n'.join(entries)+'\n')
        command=[str(FFMPEG),'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(listing),
            '-fps_mode','vfr','-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart',str(target)]
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    receipt={'identity':identity,'path':str(target),'sha256':sha(target),'frames':len(rows)+1,
        'display_size':list(panel(rows[0],choices).size),'timestamp_quantization_ms':1}
    save_json(manifest,receipt);print('MEDIA_COMPLETE',name,flush=True);return receipt


def main():
    MEDIA.mkdir(exist_ok=True);(RUN/'tmp').mkdir(exist_ok=True)
    rows=lines(OUT/'evaluation_manifest.jsonl');jobs=[]
    for scene in sorted({r['scene'] for r in rows}):
        for quality in ('30k','5k'):
            selected=sorted([r for r in rows if r['scene']==scene and r['quality']==quality and r['cohort']=='long_multi'],key=lambda r:r['frame_index'])
            jobs.append((f'history_{scene}_{quality}',selected,HISTORY))
            if quality=='30k':jobs.append((f'methods_{scene}_{quality}',selected,OTHERS))
    with ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(make_video,jobs))
    save_json(MEDIA/'index.json',receipts)
    (MEDIA/'README.txt').write_text('统一七指标视觉对比（512×288 共同基准）\n\n'
        'history 视频：Input、官方A0、微调A0；Real GT、官方A3、微调A3。\n'
        'methods 视频：Input/U/Static；Real GT/Strength/Rank；MoE B1/B2/B3。MoE的B1/B2不是Self-Rollout训练。\n'
        '同一面板为相同曝光，白色背景。按原时间戳以1ms显示精度播放，末帧重复仅用于设置播放时长。\n'
        'MP4为H.264/yuv420p，Mac可直接播放；PNG保留三个固定时刻的无损面板。\n'
        '视频压缩及播放时长处理仅用于查看，全部指标来自原始无损PNG及原始固定片段。\n'
        '三个场景均为正式共同测试集，夜间1081旧展示材料另存原研究目录，未混入测试。\n')
    print('MEDIA_ALL_COMPLETE',len(receipts),flush=True)


if __name__=='__main__':main()
