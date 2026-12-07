#!/usr/bin/env python3
"""Create a white, lightly labelled viewing package from frozen RGB outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from history_protocol import read_groups, sha256_file, atomic_json
from make_videos import verify_video_timestamps
from make_diagnostic_videos import load_branch, checked_rgb, check_intervention

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT.parent/'dh_tau/review/20261202_tau_v1/runtime/sysroot/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
MANIFEST = ROOT/'audit/data_long_v1_frames.jsonl'
MAIN_LABELS = ['待修复输入', '真实图像 GT', 'A0  无历史', 'A1  真实历史', 'A2  原输入历史', 'A3  自身历史']
COLORS = ['#374151', '#374151', '#176bb2', '#087f62', '#8a5600', '#944a94']


def panel_boxes(kind):
    if kind == 'main':
        return [(12+(j%3)*636, 76+(j//3)*391, 636+(j%3)*636, 427+(j//3)*391) for j in range(6)]
    return [(24+(j%2)*624, 80+(j//2)*388, 632+(j%2)*624, 422+(j//2)*388) for j in range(4)]


def compose(kind, images, labels, title, footer):
    size = (1920, 864) if kind == 'main' else (1280, 864)
    canvas = Image.new('RGB', size, 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(FONT), 21)
    title_font = ImageFont.truetype(str(FONT), 25)
    foot_font = ImageFont.truetype(str(FONT), 20)
    draw.text((24, 13), title, font=title_font, fill='#20252b')
    boxes = panel_boxes(kind)
    for j, (im, label, box) in enumerate(zip(images, labels, boxes)):
        x0, y0, x1, y1 = box
        thumb = im.resize((x1-x0, y1-y0), Image.Resampling.BILINEAR)
        canvas.paste(thumb, (x0, y0))
        color = COLORS[j] if kind == 'main' else '#374151'
        draw.text((x0+3, y0-27), label, font=font, fill=color)
    draw.text((24, 833), footer, font=foot_font, fill='#52606d')
    return canvas


def rgb(path, expected):
    image, digest = checked_rgb(path, expected)
    return image, {'path': str(Path(path).resolve()), 'sha256': digest}


def main_frame(row, records, position, total, origin):
    images, sources = [], []
    for role in ['input', 'gt']:
        im, meta = rgb(row['paths'][role], row['file_sha256'][role])
        images.append(im); sources.append({'panel': role, **meta})
    for method in ['A0', 'A1', 'A2', 'A3']:
        r = records[method][position]
        im, meta = rgb(r['output_path'], r['output_sha256'])
        images.append(im); sources.append({'panel': method, **meta})
    step = row['reconstruction_step']//1000
    tag = '夜间补充' if row['research_split'] == 'train' else '多对象回插'
    title = f"{row['scene']}  ·  {step}k  ·  {tag}"
    footer = f"帧 {position+1} / {total}  ·  {(row['timestamp_us']-origin)/1e6:.2f} s"
    return compose('main', images, MAIN_LABELS, title, footer), sources


def diagnostic_frame(row, clean, perturbed, index, origin):
    images, sources = [], []
    for label, path, expected in [
        ('input', row['paths']['input'], row['file_sha256']['input']),
        ('clean', clean['output_path'], clean['output_sha256']),
        ('perturb', perturbed['output_path'], perturbed['output_sha256'])]:
        im, meta = rgb(path, expected); images.append(im); sources.append({'panel': label, **meta})
    delta = np.minimum(np.abs(np.asarray(images[2], dtype=np.int16)-np.asarray(images[1], dtype=np.int16))*8,255).astype(np.uint8)
    images.append(Image.fromarray(delta))
    state = '原扰动图已移出历史' if index >= 4 else '原扰动图仍在历史中'
    footer = f"后续第 {index+1} 帧  ·  {(row['timestamp_us']-origin)/1e6:.2f} s  ·  {state}"
    title = f"{row['scene']}  ·  5k  ·  历史扰动"
    labels = ['待修复输入', '正常反馈', '扰动后反馈', '输出差异 ×8']
    return compose('diagnostic', images, labels, title, footer), sources


def witness_image(original, edited, info, row):
    a = original.copy(); b = edited.copy()
    box = info['box_xyxy_pixels']
    for im in [a,b]: ImageDraw.Draw(im).rectangle(box, outline='#b56d00', width=5)
    images = [a,b,original.crop(box),edited.crop(box)]
    return compose('diagnostic', images, ['原历史图', '局部加亮后', '原局部（放大）', '加亮局部（放大）'],
        f"{row['scene']}  ·  扰动位置", '仅修改一张历史图  ·  中央区域 RGB +8/255')


def write_job(job, out, work, groups, manifest_sha):
    key, kind = tuple(job['key']), job['kind']
    rows = groups[key]
    base = ROOT/'runs/long_v1'/key[0]/f'step{key[1]}'/key[2]
    job_id = f'{rows[0]["scene"]}_{key[1]}_{kind}'
    audit_dir = work/job_id; audit_dir.mkdir(parents=True, exist_ok=False)
    provenance = {}; records = {}
    if kind == 'main':
        for method in ['A0','A1','A2','A3']:
            header, records[method], subset, provenance[method] = load_branch(base,method,key,rows,manifest_sha)
            if subset != rows: raise ValueError('Incomplete main window')
        folder = '03_夜间补充' if rows[0]['research_split']=='train' else '01_主要对比'
        name = f"{rows[0]['scene']}_{key[1]//1000}k_六图对比.mp4"
        render_rows = rows
    else:
        ch, clean, render_rows, provenance['clean'] = load_branch(base,'clean',key,rows,manifest_sha)
        ph, perturbed, other_rows, provenance['perturb'] = load_branch(base,'perturb',key,rows,manifest_sha)
        if render_rows != other_rows: raise ValueError('Mismatched diagnostic exposures')
        for field in ['protocol_sha256','model_sha256','start_position','end_position_exclusive','initial_history','diagnostics']:
            if ch[field] != ph[field]: raise ValueError(f'Different fork state: {field}')
        original, edited, info = check_intervention(base,ph,perturbed[0],rows)
        folder = '02_扰动传播'; name = f"{rows[0]['scene']}_5k_扰动传播.mp4"
        witness = out/folder/f"{rows[0]['scene']}_扰动位置.png"
        witness.parent.mkdir(parents=True,exist_ok=True)
        witness_image(original,edited,info,rows[0]).save(witness)
        atomic_json(audit_dir/'intervention.json',info)
    target = out/folder/name; target.parent.mkdir(parents=True,exist_ok=True)
    tmp = audit_dir/'frames'; tmp.mkdir()
    checks = {}; images_out = []
    selected = {0,len(render_rows)//2,len(render_rows)-1}
    source_count = 0
    with (audit_dir/'sources.jsonl').open('w') as provenance_file:
        for i,row in enumerate(render_rows):
            if kind=='main': canvas,sources = main_frame(row,records,i,len(rows),rows[0]['timestamp_us'])
            else: canvas,sources = diagnostic_frame(row,clean[i],perturbed[i],i,rows[0]['timestamp_us'])
            fp = tmp/f'{i:06d}.png'; canvas.save(fp,compress_level=2)
            provenance_file.write(json.dumps({'position':i,'frame_index':row['frame_index'],'sample_data_token':row['sample_data_token'],
                'timestamp_us':row['timestamp_us'],'sources':sources},ensure_ascii=False)+'\n')
            source_count += len(sources)
            if i in selected:
                check_file = audit_dir/f'check_{i:06d}.png'; canvas.save(check_file)
                checks[str(i)] = {'file':str(check_file.resolve()),'sha256':sha256_file(check_file),'sources':sources}
            if kind=='main' and i in {len(rows)//2,len(rows)-1}:
                label = '中段' if i==len(rows)//2 else '末帧'
                still = out/'04_对照图片'/f"{row['scene']}_{key[1]//1000}k_{label}.png"
                still.parent.mkdir(parents=True,exist_ok=True);canvas.save(still)
                images_out.append(str(still.relative_to(out)))
    deltas = [(b['timestamp_us']-a['timestamp_us'])/1e6 for a,b in zip(render_rows,render_rows[1:])]
    durations = deltas+[statistics.median(deltas)]
    concat = audit_dir/'timestamps.ffconcat'
    lines = ['ffconcat version 1.0']
    for i,duration in enumerate(durations):
        lines += [f"file 'frames/{i:06d}.png'",'option framerate 1000',f'duration {duration:.6f}']
    lines += [f"file 'frames/{len(render_rows)-1:06d}.png'",'option framerate 1000']
    concat.write_text('\n'.join(lines)+'\n')
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    with (audit_dir/'encode.log').open('w') as log:
        subprocess.run([exe,'-y','-hide_banner','-f','concat','-safe','0','-i',str(concat),'-an',
            '-c:v','libx264','-threads','4','-preset','fast','-crf','18','-pix_fmt','yuv420p','-bf','0',
            '-fps_mode','vfr','-enc_time_base','1:1000','-video_track_timescale','1000000','-movflags','+faststart',str(target)],
            stdout=log,stderr=subprocess.STDOUT,check=True)
    expected = [(r['timestamp_us']-render_rows[0]['timestamp_us'])/1e6 for r in render_rows]+[sum(durations)]
    pts,packet_durations,seconds,error = verify_video_timestamps(exe,target,expected,audit_dir/'decode.log')
    # Remove only this export's intermediate sheets after full video decode.
    for f in tmp.glob('*.png'): f.unlink()
    tmp.rmdir()
    receipt={'complete':True,'kind':kind,'key':list(key),'research_split':rows[0]['research_split'],
        'file':str(target.resolve()),'package_file':str(target.relative_to(out)),'sha256':sha256_file(target),
        'resolution':[1920,864] if kind=='main' else [1280,864],'panel_boxes_xyxy':panel_boxes(kind),
        'resize':'Pillow BILINEAR; entire image, no crop','panels':MAIN_LABELS if kind=='main' else ['input','clean','perturb','abs(perturb-clean)*8'],
        'physical_exposures':len(render_rows),'decoded_frames':len(pts),'duration_seconds':seconds,
        'expected_pts_seconds':expected,'presentation_timestamps_seconds':pts,'maximum_timestamp_error_seconds':error,
        'last_packet_duration_seconds':packet_durations[-1],'end_marker':'one repeated image for 1ms; not a new exposure',
        'keyframe_checks':checks,'verified_source_image_reads':source_count,'sources_jsonl_sha256':sha256_file(audit_dir/'sources.jsonl'),
        'method_provenance':provenance,'manifest_sha256':manifest_sha,'script_sha256':sha256_file(__file__),'stills':images_out}
    atomic_json(audit_dir/'receipt.json',receipt)
    print(json.dumps({'complete':job_id,'file':receipt['package_file'],'seconds':seconds},ensure_ascii=False),flush=True)
    return receipt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--preview-only',action='store_true');a=ap.parse_args()
    groups=read_groups(MANIFEST);msha=sha256_file(MANIFEST)
    if a.preview_only:
        a.output.mkdir(parents=True,exist_ok=False)
        key=next(k for k in groups if k[0].startswith('scene-0103') and k[1:]==(5000,'multi'))
        rows=groups[key];base=ROOT/'runs/long_v1'/key[0]/'step5000/multi';records={}
        for m in ['A0','A1','A2','A3']:_,records[m],_,_=load_branch(base,m,key,rows,msha)
        canvas,_=main_frame(rows[len(rows)//2],records,len(rows)//2,len(rows),rows[0]['timestamp_us'])
        canvas.save(a.output/'main.png')
        _,c,rs,_=load_branch(base,'clean',key,rows,msha);ph,p,_,_=load_branch(base,'perturb',key,rows,msha)
        canvas,_=diagnostic_frame(rs[5],c[5],p[5],5,rows[0]['timestamp_us']);canvas.save(a.output/'diagnostic.png')
        original,edited,info=check_intervention(base,ph,p[0],rows)
        witness_image(original,edited,info,rows[0]).save(a.output/'witness.png')
        print(str(a.output));return
    a.output.mkdir(parents=True,exist_ok=False);a.work.mkdir(parents=True,exist_ok=False)
    jobs=[]
    for key,rows in sorted(groups.items()):
        if key[2]!='multi':continue
        jobs.append({'key':list(key),'kind':'main'})
        if rows[0]['research_split']=='test' and key[1]==5000:jobs.append({'key':list(key),'kind':'diagnostic'})
    plan={'time_utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':msha,'jobs':jobs,
        'selection':'all 3 test scenes at both steps in multi; all 3 test 5k multi diagnostics; 1 train scene at both steps as separate supplement; fixed middle/last stills',
        'style':'white surrounding canvas, short Chinese labels; unedited source image panels',
        'script_sha256':sha256_file(__file__),'font_sha256':sha256_file(FONT)}
    atomic_json(a.work/'plan.json',plan)
    receipts=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(write_job,j,a.output,a.work,groups,msha) for j in jobs]
        for f in as_completed(futures):receipts.append(f.result())
    atomic_json(a.work/'receipt.json',{'complete':True,'videos':len(receipts),'contact_sheets':16,'intervention_images':3,'jobs':receipts,'plan_sha256':sha256_file(a.work/'plan.json')})
    print(json.dumps({'complete':True,'videos':len(receipts),'contact_sheets':16,'intervention_images':3}),flush=True)


if __name__=='__main__':main()
