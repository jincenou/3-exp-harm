#!/usr/bin/env python3
"""Create a fixed VP9 browser preview, preserving every original VFR timestamp.

The MP4 and its receipt are immutable inputs. WebM is a second lossy display
derivative; scientific metrics continue to use original PNG model outputs.
"""
import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np

from history_protocol import atomic_json,sha256_file
from make_videos import verify_video_timestamps


ENCODING={'codec':'libvpx-vp9','pixel_format':'yuv420p','deadline':'realtime','cpu_used':8,
          'threads':2,'row_mt':1,'crf':32,'bitrate':0,'lag_in_frames':0,'auto_alt_ref':0,
          'keyframe_interval':48,'fps_mode':'passthrough','encoder_time_base':'1:1000'}


def decoded_samples(path,indices):
    expression='select='+'+'.join(f'eq(n\\,{i})' for i in indices)
    reader=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24',input_params=['-threads','2'],
        output_params=['-vf',expression,'-vsync','0'])
    metadata=next(reader);width,height=metadata['size']
    frames=[np.frombuffer(raw,np.uint8).reshape(height,width,3).copy() for raw in reader]
    reader.close()
    if len(frames)!=len(indices):
        raise ValueError(f'Decoded preview sample count mismatch: {path}')
    return frames


def compare_contents(source,preview,receipt):
    n=receipt['physical_exposures'];indices=sorted(set([0,n//2,n-1,n]))
    # Decode the sources sequentially: only one two-thread decoder at a time.
    original=decoded_samples(source,indices);derived=decoded_samples(preview,indices)
    count=len(receipt['panels']);columns=3 if count==6 else 2;stride=324 if count==6 else 330
    result=[]
    for index,a,b in zip(indices,original,derived):
        if a.shape!=b.shape:
            raise ValueError('Preview changed the display dimensions')
        error=np.abs(a.astype(np.int16)-b.astype(np.int16))
        panels={}
        for j,label in enumerate(receipt['panels']):
            x,y=(j%columns)*512,(j//columns)*stride+32
            panels[label]=float(error[y:y+288,x:x+512].mean())
        if max(panels.values())>10:
            raise ValueError(f'Preview content differs excessively: frame {index}, {panels}')
        result.append({'video_frame_index':index,'rgb_mae_uint8':float(error.mean()),
            'rgb_abs_error_p99_uint8':float(np.quantile(error,.99)),'panel_rgb_mae_uint8':panels})
    return {'sampled_frame_indices':indices,'sampling':'first/middle/last exposure plus final end marker',
            'tolerance_panel_rgb_mae_uint8':10,'checks':result,'passed':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    args=p.parse_args();source=args.source.resolve();source_receipt=args.receipt.resolve()
    original=json.loads(source_receipt.read_text());source_sha=sha256_file(source)
    receipt_sha=sha256_file(source_receipt)
    if source_sha!=original['sha256'] or Path(original['file']).resolve()!=source:
        raise ValueError('Original MP4 does not match its accepted receipt')
    destination=source.with_name('preview.webm');preview_receipt=source.with_name('preview_receipt.json')
    if preview_receipt.exists():
        old=json.loads(preview_receipt.read_text())
        if (old['source_mp4_sha256']!=source_sha or old['source_receipt_sha256']!=receipt_sha
                or old['encoding']!=ENCODING or old['webm_sha256']!=sha256_file(destination)):
            raise ValueError('Existing preview belongs to another source or encoding identity')
        print(json.dumps({'status':'already_verified','file':str(destination)}),flush=True)
        return
    temporary=source.with_name('preview.tmp.webm');exe=imageio_ffmpeg.get_ffmpeg_exe()
    command=[exe,'-y','-hide_banner','-threads','2','-i',str(source),'-an','-c:v','libvpx-vp9',
        '-deadline','realtime','-cpu-used','8','-row-mt','1','-threads','2','-crf','32','-b:v','0',
        '-lag-in-frames','0','-auto-alt-ref','0','-g','48','-fps_mode','passthrough','-enc_time_base','1:1000',
        '-pix_fmt','yuv420p',str(temporary)]
    with source.with_name('preview_encode.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    expected=original['presentation_timestamps_seconds']
    pts,durations,seconds,error=verify_video_timestamps(exe,temporary,expected,source.with_name('preview_decode.log'))
    if error>.001 or len(pts)!=original['decoded_frames'] or abs(durations[-1]-.001)>1e-9:
        raise ValueError('Preview changed a source timestamp or the 1ms end marker')
    content=compare_contents(source,temporary,original)
    if sha256_file(source)!=source_sha or sha256_file(source_receipt)!=receipt_sha:
        raise ValueError('Original MP4/receipt changed during preview generation')
    temporary.replace(destination)
    result={'file':str(destination),'mime_type':'video/webm','codec':'vp9','webm_sha256':sha256_file(destination),
        'source_mp4':str(source),'source_mp4_sha256':source_sha,'source_receipt':str(source_receipt),
        'source_receipt_sha256':receipt_sha,'encoding':ENCODING,'physical_exposures':original['physical_exposures'],
        'decoded_frames':len(pts),'presentation_timestamps_seconds':pts,'decoded_packet_durations_seconds':durations,
        'duration_seconds':seconds,'maximum_timestamp_error_to_mp4_seconds':error,'end_marker_duration_seconds':durations[-1],
        'decoded_content_comparison':content,'preview_script_sha256':sha256_file(__file__),
        'scientific_use':'second lossy display derivative only; all scientific metrics remain based on original PNG outputs',
        'original_mp4_and_receipt_unchanged':True}
    atomic_json(preview_receipt,result)
    print(json.dumps({'file':str(destination),'decoded_frames':len(pts),'maximum_timestamp_error_seconds':error,
        'maximum_panel_rgb_mae_uint8':max(max(r['panel_rgb_mae_uint8'].values()) for r in content['checks'])}),flush=True)


if __name__=='__main__':
    main()
