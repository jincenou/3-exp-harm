"""Correct H264 signalling for Mac without changing decoded images or times."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import zipfile

import imageio_ffmpeg
from core_metrics import ROOT,save,sha


def main():
    previous=ROOT/'audit/trained_media_delivery_v1.json';started=time.monotonic()
    while not previous.exists():
        if time.monotonic()-started>7200:raise TimeoutError('Media export incomplete')
        time.sleep(15)
    raw=ROOT/'exports/训练基线_历史对照_白底视频图片'
    output=ROOT/'exports/训练基线_历史对照_Mac';output.mkdir(exist_ok=False)
    work=ROOT/'audit/trained_media_mac_v1';work.mkdir(exist_ok=False)
    ff=imageio_ffmpeg.get_ffmpeg_exe();source_files=sorted(p for p in raw.rglob('*') if p.is_file())

    def run(args):return subprocess.run([ff,'-hide_banner',*args],capture_output=True,text=True,check=True)

    def header(path,log):
        result=run(['-i',str(path),'-map','0:v:0','-frames:v','1','-c:v','copy','-bsf:v','trace_headers','-f','null','-'])
        log.write_text(result.stderr)
        fields={}
        for key in ['level_idc','max_num_ref_frames','pic_width_in_mbs_minus1','pic_height_in_map_units_minus1',
            'num_units_in_tick','time_scale','fixed_frame_rate_flag','nal_hrd_parameters_present_flag',
            'vcl_hrd_parameters_present_flag','max_num_reorder_frames','max_dec_frame_buffering']:
            values=re.findall(r'\b'+key+r'\s+[01]+\s+=\s+(\d+)',result.stderr)
            if not values:raise ValueError('Missing H264 field '+key)
            fields[key]=int(values[0])
        return fields

    def one(source):
        relative=source.relative_to(raw);target=output/relative;target.parent.mkdir(parents=True,exist_ok=True)
        original_sha=sha(source)
        if source.suffix!='.mp4':
            shutil.copyfile(source,target)
            if sha(target)!=original_sha:raise ValueError('Copy changed bytes')
            return dict(file=str(relative),operation='identical_copy',sha256=original_sha)
        wd=work/source.stem;wd.mkdir()
        command=['-y','-i',str(source),'-map','0:v:0','-c:v','copy','-bsf:v',
            'h264_metadata=tick_rate=48:fixed_frame_rate_flag=0:level=auto',
            '-video_track_timescale','1000000','-movflags','+faststart',str(target)]
        result=run(command);(wd/'remux.log').write_text(result.stderr)
        before=header(source,wd/'source_header.log');after=header(target,wd/'target_header.log')
        if after['level_idc']>41 or after['time_scale']!=48 or after['num_units_in_tick']!=1 or after['fixed_frame_rate_flag']!=0:
            raise ValueError('Incorrect Mac playback header')
        if any(before[k]!=after[k] for k in before if k not in ['level_idc','time_scale']):
            raise ValueError('Unexpected video coding metadata change')
        hashes=[]
        for name,path in [('source',source),('target',target)]:
            result=run(['-i',str(path),'-map','0:v:0','-pix_fmt','rgb24','-threads','2','-fps_mode','passthrough',
                '-enc_time_base','1:1000000','-f','framemd5','-'])
            (wd/f'{name}.framemd5').write_text(result.stdout);hashes.append(result.stdout)
        if hashes[0]!=hashes[1] or sha(source)!=original_sha:
            raise ValueError('Decoded RGB pixels or timing changed')
        record=dict(file=str(relative),operation='H264 metadata stream copy; no image re-encoding',
            source_sha256=original_sha,sha256=sha(target),decoded_pixels_pts_duration_identical=True,
            frames=sum(bool(line) and not line.startswith('#') for line in hashes[0].splitlines()),header=after)
        save(wd/'receipt.json',record);print(json.dumps({'complete':str(relative)},ensure_ascii=False),flush=True)
        return record
    with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(one,source_files))
    archive=ROOT/'exports/训练基线_历史对照_Mac下载.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,arcname=str(p.relative_to(output.parent)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('ZIP failed CRC verification')
    save(ROOT/'audit/trained_media_mac_delivery_v1.json',dict(status='passed',archive=str(archive),
        archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,files=records,
        source_delivery_sha256=sha(previous),code_sha256=sha(__file__),
        explanation='Reuses the previously validated H264 metadata correction. All decoded RGB frames, timestamps and durations match original exports exactly.'))
    print(json.dumps({'status':'passed','archive':str(archive)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
