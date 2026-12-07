#!/usr/bin/env python3
"""Decode first/middle/last/end-marker frames and check every video panel.

This verifies display contents against the immutable source images, separately
from per-frame exposure/PTS checks. It is a compression-tolerant RGB display
audit, not a scientific image-quality metric.
"""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw

from history_protocol import atomic_json,read_groups,sha256_file


def image(path,expected=None):
    if expected and sha256_file(path)!=expected:
        raise ValueError(f'Source image changed: {path}')
    with Image.open(path) as im:
        return im.convert('RGB')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--dataset',choices=['val_v1','long_v1'],action='append')
    a=p.parse_args();root=a.root.resolve()
    index=json.loads((root/'videos/all_receipts.json').read_text())
    manifest_paths={'val_v1':root/'audit/data_val_matched_frames.jsonl','long_v1':root/'audit/data_long_v1_frames.jsonl'}
    groups={};results=[]
    for receipt in index['videos']:
        dataset,kind=receipt['dataset'],receipt['kind']
        if a.dataset and dataset not in a.dataset:
            continue
        path=Path(receipt['file'])
        if sha256_file(path)!=receipt['sha256']:
            raise ValueError(f'Video changed: {path}')
        if dataset not in groups:
            groups[dataset]=read_groups(manifest_paths[dataset])
        all_rows=groups[dataset][tuple(receipt['key'])]
        by_frame={r['frame_index']:r for r in all_rows}
        seq,step,edit=receipt['key'];base=root/'runs'/dataset/seq/f'step{step}'/edit
        if kind=='main':
            frames=[r['frame_index'] for r in all_rows]
            labels=['input','GT','A0','A1','A2','A3']
            shape=(680,1536,3)
        else:
            frames=[r['frame_index'] for r in receipt['annotations']]
            labels=['input','clean','perturb','absolute_RGB_difference']
            shape=(744,1024,3)
        n=len(frames);sampled=sorted(set([0,n//2,n-1,n]))
        expression='select='+'+'.join(f'eq(n\\,{i})' for i in sampled)
        reader=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24',input_params=['-threads','2'],
            output_params=['-vf',expression,'-vsync','0'])
        metadata=next(reader)
        checks=[]
        for video_index,raw in zip(sampled,reader):
            decoded=np.frombuffer(raw,np.uint8).reshape(shape)
            source_index=min(video_index,n-1);frame=frames[source_index];row=by_frame[frame]
            source_paths=[row['paths']['input']]
            expected=[image(source_paths[0],row.get('file_sha256',{}).get('input'))]
            if kind=='main':
                source_paths += [row['paths']['gt']]+[str(base/m/f'{frame:06d}.png') for m in labels[2:]]
                expected += [image(source_paths[1],row.get('file_sha256',{}).get('gt'))]+[image(p) for p in source_paths[2:]]
            else:
                source_paths += [str(base/m/f'{frame:06d}.png') for m in ['clean','perturb']]
                expected += [image(p) for p in source_paths[1:]]
                absolute=np.abs(np.array(expected[2],dtype=np.int16)-np.array(expected[1],dtype=np.int16))
                expected.append(Image.fromarray(np.minimum(absolute*8,255).astype(np.uint8)))
            for j,(label,reference) in enumerate(zip(labels,expected)):
                thumb=reference.resize((512,288),Image.Resampling.BILINEAR)
                if kind=='diagnostic':
                    box=receipt['intervention']['region_xyxy_normalized']
                    ImageDraw.Draw(thumb).rectangle([round(box[0]*512),round(box[1]*288),round(box[2]*512),round(box[3]*288)],
                        outline=(255,220,40),width=2)
                columns=3 if kind=='main' else 2;stride=324 if kind=='main' else 330
                x,y=(j%columns)*512,(j//columns)*stride+32
                patch=decoded[y:y+288,x:x+512]
                absolute=np.abs(patch.astype(np.int16)-np.asarray(thumb).astype(np.int16))
                mae=float(absolute.mean());p99=float(np.quantile(absolute,.99))
                if mae>10:
                    raise ValueError(f'Decoded panel content mismatch: {path}, frame {video_index}, panel {label}, RGB MAE {mae}')
                checks.append({'video_frame_index':video_index,'physical_frame_index':frame,'panel':label,
                    'rgb_mae_uint8':mae,'rgb_abs_error_p99_uint8':p99})
        reader.close()
        if len(checks)!=len(sampled)*len(labels):
            raise ValueError(f'Not all selected frames/panels decoded: {path}')
        result={'dataset':dataset,'kind':kind,'key':receipt['key'],'video':str(path),'video_sha256':receipt['sha256'],
            'sampling':'first, middle, last physical exposure, final duplicate end marker; every panel at each sampled frame',
            'sampled_video_frame_indices':sampled,'panel_names':labels,'checks':checks,
            'maximum_panel_rgb_mae_uint8':max(c['rgb_mae_uint8'] for c in checks),
            'tolerance_rgb_mae_uint8':10,'passed':True,'audit_script_sha256':sha256_file(__file__)}
        atomic_json(path.with_name('panel_content_audit.json'),result);results.append(result)
        print(json.dumps({'dataset':dataset,'kind':kind,'key':receipt['key'],
            'maximum_panel_rgb_mae_uint8':result['maximum_panel_rgb_mae_uint8']}),flush=True)
    suffix='_'.join(a.dataset) if a.dataset else 'all'
    atomic_json(root/'videos'/f'panel_content_audit_{suffix}.json',{'videos':results,'count':len(results),'passed':bool(results)})


if __name__=='__main__':
    main()
