#!/usr/bin/env python3
"""Independently verify the white presentation export without its renderer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/'audit/data_long_v1_frames.jsonl'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def rgb(path, expected=None):
    if expected is not None:
        assert sha(path) == expected, path
    with Image.open(path) as image:
        assert image.mode == 'RGB', path
        image.load()
        return image.copy()


def expected_boxes(kind):
    if kind == 'main':
        return [[12+(i%3)*636,76+(i//3)*391,636+(i%3)*636,427+(i//3)*391] for i in range(6)]
    return [[24+(i%2)*624,80+(i//2)*388,632+(i%2)*624,422+(i//2)*388] for i in range(4)]


def white_margin(array):
    pixels = np.concatenate([array[:, :8].reshape(-1,3), array[:, -8:].reshape(-1,3)])
    result = {'mean_rgb':pixels.mean(axis=0).tolist(), 'minimum_channel':int(pixels.min())}
    assert min(result['mean_rgb']) >= 250 and result['minimum_channel'] >= 240, result
    return result


def source_panels(source):
    images = [rgb(s['path'],s['sha256']) for s in source['sources']]
    if len(images) == 3:
        diff = np.minimum(np.abs(np.asarray(images[2],dtype=np.int16)-np.asarray(images[1],dtype=np.int16))*8,255).astype(np.uint8)
        images.append(Image.fromarray(diff))
    return images


def compare_panels(array, images, boxes, tolerance):
    result = []
    for i,(image,box) in enumerate(zip(images,boxes)):
        x0,y0,x1,y1 = box
        expected = np.asarray(image.resize((x1-x0,y1-y0),Image.Resampling.BILINEAR))
        actual = array[y0:y1,x0:x1]
        assert actual.shape == expected.shape
        error = np.abs(actual.astype(np.int16)-expected.astype(np.int16))
        mae = float(error.mean())
        assert mae <= tolerance, (i,mae,tolerance)
        result.append({'panel':i,'rgb_mae_uint8':mae,'p99_absolute_channel_error':float(np.quantile(error,.99))})
    assert len(result) == len(boxes)
    return result


def audit_one(receipt_path, manifest_groups, package):
    receipt = read(receipt_path)
    assert receipt['complete'] is True
    video = Path(receipt['file'])
    assert video.resolve() == (package/receipt['package_file']).resolve()
    assert sha(video) == receipt['sha256']
    key = tuple(receipt['key']);kind = receipt['kind']
    all_frames = manifest_groups[key]
    assert key[2] == 'multi'
    if kind == 'diagnostic':
        assert key[1] == 5000 and all_frames[0]['research_split'] == 'test'
    base = ROOT/'runs/long_v1'/key[0]/f'step{key[1]}'/key[2]
    methods = ['A0','A1','A2','A3'] if kind == 'main' else ['clean','perturb']
    method_rows = {}
    expected_indices = None
    for method in methods:
        directory = base/method
        for name in ['run.json','summary.json','predictions.jsonl']:
            assert sha(directory/name) == receipt['method_provenance'][method][name+'_sha256']
        header = read(directory/'run.json')
        assert header['key'] == list(key) and header['branch'] == method
        indices = header['expected_frame_indices']
        if expected_indices is None:expected_indices = indices
        assert expected_indices == indices
        records = rows(directory/'predictions.jsonl')
        assert [r['frame_index'] for r in records] == indices
        method_rows[method] = {r['frame_index']:r for r in records}
    by_index = {r['frame_index']:r for r in all_frames}
    frames = [by_index[i] for i in expected_indices]
    if kind == 'main':assert frames == all_frames
    source_path = receipt_path.parent/'sources.jsonl'
    assert sha(source_path) == receipt['sources_jsonl_sha256']
    sources = rows(source_path)
    assert len(sources) == len(frames) == receipt['physical_exposures']
    for i,(source,frame) in enumerate(zip(sources,frames)):
        assert source['position'] == i
        for field in ['frame_index','sample_data_token','timestamp_us']:
            assert source[field] == frame[field]
        expected_sources = [('input',frame['paths']['input'],frame['file_sha256']['input'])]
        if kind == 'main':expected_sources.append(('gt',frame['paths']['gt'],frame['file_sha256']['gt']))
        for method in methods:
            r = method_rows[method][frame['frame_index']]
            for field in ['frame_index','sample_data_token','timestamp_us']:
                assert r[field] == frame[field]
            expected_sources.append((method,r['output_path'],r['output_sha256']))
        assert len(source['sources']) == len(expected_sources)
        for recorded,(panel,path,digest) in zip(source['sources'],expected_sources):
            assert recorded['panel'] == panel and Path(recorded['path']).resolve() == Path(path).resolve() and recorded['sha256'] == digest
    expected_pts = [(r['timestamp_us']-frames[0]['timestamp_us'])/1e6 for r in frames]
    expected_pts.append(expected_pts[-1]+statistics.median([b-a for a,b in zip(expected_pts,expected_pts[1:])]))
    assert all(abs(a-b)<1e-8 for a,b in zip(receipt['expected_pts_seconds'],expected_pts))
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    decoded = subprocess.run([exe,'-hide_banner','-xerror','-threads','2','-i',str(video),'-vf','showinfo','-fps_mode','passthrough','-f','null','-'],capture_output=True,text=True,check=True)
    values = re.findall(r'\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([-+.\deE]+)\s+duration:\s*\d+\s+duration_time:([-+.\deE]+)',decoded.stderr)
    pts = [float(v[0]) for v in values];durations = [float(v[1]) for v in values]
    assert len(pts) == len(expected_pts) == receipt['decoded_frames']
    max_error = max(abs(a-b) for a,b in zip(pts,expected_pts))
    assert max_error <= .0015 and all(b>a for a,b in zip(pts,pts[1:]))
    assert all(d>0 for d in durations) and abs(durations[-1]-.001)<.0001
    boxes = expected_boxes(kind)
    assert receipt['panel_boxes_xyxy'] == boxes
    width,height = receipt['resolution']
    assert [width,height] == ([1920,864] if kind=='main' else [1280,864])
    n = len(frames);selected = sorted({0,n//2,n-1,n})
    expression = 'select='+'+'.join(f'eq(n\\,{i})' for i in selected)
    reader = imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24',input_params=['-threads','2'],output_params=['-vf',expression,'-vsync','0'])
    next(reader);sample_checks=[]
    for i,raw in zip(selected,reader):
        image = np.frombuffer(raw,np.uint8).reshape(height,width,3)
        source = sources[min(i,n-1)]
        panels = source_panels(source)
        sample_checks.append({'video_index':i,'physical_frame_index':source['frame_index'],'panels':compare_panels(image,panels,boxes,10),'white_margin':white_margin(image)})
    reader.close();assert len(sample_checks)==len(selected)
    still_checks=[]
    for i in sorted({n//2,n-1}):
        check = receipt['keyframe_checks'][str(i)]
        canvas = rgb(check['file'],check['sha256'])
        compare_panels(np.asarray(canvas),source_panels(sources[i]),boxes,0)
        white_margin(np.asarray(canvas))
        if kind=='main':
            suffix = '中段' if i==n//2 else '末帧'
            path = package/'04_对照图片'/f"{all_frames[0]['scene']}_{key[1]//1000}k_{suffix}.png"
            assert str(path.relative_to(package)) in receipt['stills']
            assert np.array_equal(np.asarray(rgb(path)),np.asarray(canvas))
            still_checks.append({'file':str(path),'sha256':sha(path),'panels_exact_to_native_resizing':True})
    witness_check = None
    if kind=='diagnostic':
        info=read(receipt_path.parent/'intervention.json')
        original=rgb(info['source'],info['original_sha256']);edited=rgb(info['destination'],info['edited_sha256'])
        box=info['box_xyxy_pixels'];a=np.asarray(original,dtype=np.int16).copy()
        a[box[1]:box[3],box[0]:box[2]]+=np.asarray(info['delta_rgb_8bit'],np.int16)
        assert np.array_equal(np.clip(a,0,255).astype(np.uint8),np.asarray(edited))
        x=original.copy();y=edited.copy()
        for image in [x,y]:ImageDraw.Draw(image).rectangle(box,outline='#b56d00',width=5)
        path=package/'02_扰动传播'/f"{all_frames[0]['scene']}_扰动位置.png"
        witness=np.asarray(rgb(path))
        compare_panels(witness,[x,y,original.crop(box),edited.crop(box)],boxes,0);white_margin(witness)
        witness_check={'file':str(path),'sha256':sha(path),'exact_registered_history_edit':True,'full_image_panels_only_marked_in_witness':True}
    return {'status':'passed','kind':kind,'key':list(key),'receipt_sha256':sha(receipt_path),'video_sha256':sha(video),
        'exposures_checked':len(frames),'decoded_frames':len(pts),'maximum_timestamp_error_seconds':max_error,
        'source_identity_rows_checked':len(sources),'sample_checks':sample_checks,'still_checks':still_checks,'witness_check':witness_check,
        'maximum_panel_rgb_mae_uint8':max(c['rgb_mae_uint8'] for s in sample_checks for c in s['panels']),
        'audit_script_sha256':sha(__file__)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True);parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    groups={}
    for row in rows(MANIFEST):groups.setdefault((row['sequence_id'],row['reconstruction_step'],row['edit_mode']),[]).append(row)
    for group in groups.values():group.sort(key=lambda r:r['timestamp_us'])
    verified={}
    while True:
        for path in sorted(args.work.glob('*/receipt.json')):
            name=path.parent.name
            if name in verified:continue
            result=audit_one(path,groups,args.package.resolve());save(args.output/f'{name}.json',result);verified[name]=result
            print(json.dumps({'verified':name,'maximum_panel_rgb_mae_uint8':result['maximum_panel_rgb_mae_uint8']}),flush=True)
        aggregate=args.work/'receipt.json'
        complete=aggregate.exists() and read(aggregate).get('complete') is True
        if complete:
            planned=read(args.work/'plan.json')['jobs']
            assert len(verified)==len(planned)==11
            assert {(v['kind'],tuple(v['key'])) for v in verified.values()}=={(j['kind'],tuple(j['key'])) for j in planned}
            assert sum(len(v['still_checks']) for v in verified.values())==16
            assert sum(v['witness_check'] is not None for v in verified.values())==3
        save(args.output/'receipt.json',{'status':'passed' if complete else 'running','complete':complete,
            'updated_utc':datetime.now(timezone.utc).isoformat(),'videos_checked':len(verified),
            'maximum_panel_rgb_mae_uint8':max([v['maximum_panel_rgb_mae_uint8'] for v in verified.values()] or [0]),
            'maximum_timestamp_error_seconds':max([v['maximum_timestamp_error_seconds'] for v in verified.values()] or [0]),
            'stills_checked':sum(len(v['still_checks']) for v in verified.values()),
            'witnesses_checked':sum(v['witness_check'] is not None for v in verified.values()),
            'audit_receipts_sha256':{n:sha(args.output/f'{n}.json') for n in verified},'audit_script_sha256':sha(__file__)})
        if complete or not args.wait:break
        time.sleep(10)


if __name__=='__main__':main()
