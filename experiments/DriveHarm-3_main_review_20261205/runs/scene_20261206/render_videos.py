"""Synchronized, timestamp-preserving video displays of existing scored PNGs."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import statistics
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'reports/videos_white'
FONT = Path('/mnt/ojc/miniconda3/envs/ab_eval/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf')
TIME_BASE = Fraction(1, 1_000_000)


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def render(scene, quality):
    import av
    import numpy as np
    import PIL
    from PIL import Image, ImageDraw, ImageFont

    manifest = ROOT / 'seven/evaluation/evaluation_manifest.jsonl'
    routes_path = ROOT / 'shared/predicted/scoring_manifest.jsonl'
    routes = {r['id']: r['selected_method'] for r in read_rows(routes_path)}
    rows = sorted([r for r in read_rows(manifest) if r['scene'] == scene
                   and r['quality'] == quality and r['cohort'] == 'long_multi'],
                  key=lambda r: r['timestamp_us'])
    if not rows or len({r['source_sequence'] for r in rows}) != 1:
        raise RuntimeError('A single continuous source sequence is required')
    dt = [b['timestamp_us'] - a['timestamp_us'] for a, b in zip(rows, rows[1:])]
    if min(dt) <= 0:
        raise RuntimeError('Source timestamps are not increasing')
    elapsed = [r['timestamp_us'] - rows[0]['timestamp_us'] for r in rows]
    durations = dict(zip(elapsed, dt + [int(statistics.median(dt))]))
    stem = scene + '_' + quality
    destination = OUT / (stem + '.mp4')
    receipt_path = OUT / (stem + '.json')
    if destination.exists() or receipt_path.exists():
        raise RuntimeError('Refusing to overwrite a previous video: ' + stem)
    temporary = OUT / (stem + '.part.mp4')
    small = ImageFont.truetype(str(FONT), 24)
    labels = ['Input', 'Real GT', 'Original Harmonizer',
              'LoRA rank-8', 'LoRA rank-16', 'Scene expert']
    methods = ['scene_A0', 'scene_uniform8', 'scene_uniform16', 'scene_predicted']
    sources = []
    with av.open(str(temporary), 'w', options={'movflags': '+faststart', 'video_track_timescale': '1000000'}) as container:
        stream = container.add_stream('libx264', rate=12)
        stream.width = 1536
        stream.height = 640
        stream.pix_fmt = 'yuv420p'
        stream.time_base = TIME_BASE
        stream.codec_context.time_base = TIME_BASE
        stream.options = {'crf': '16', 'preset': 'fast', 'bf': '0', 'threads': '2'}

        def mux(packet):
            key = int(Fraction(packet.pts) * packet.time_base / TIME_BASE)
            packet.duration = int(durations[key] * TIME_BASE / packet.time_base)
            container.mux(packet)

        for index, row in enumerate(rows):
            pictures = []
            provenance = []
            for key in ['input', 'gt']:
                path = Path(row['paths'][key])
                if digest(path) != row['sha256'][key]:
                    raise RuntimeError('Source bytes changed')
                with Image.open(path) as image:
                    picture = image.convert('RGB').resize((512, 288), Image.Resampling.LANCZOS)
                if hashlib.sha256(picture.tobytes()).hexdigest() != row['rgb_sha256'][key]:
                    raise RuntimeError('Resized display RGB differs from frozen metric RGB')
                pictures.append(picture)
                provenance.append({'panel': key, 'path': str(path), 'sha256': row['sha256'][key]})
            for method in methods:
                source = row['predictions'][method]
                path = Path(source['path'])
                if digest(path) != source['sha256']:
                    raise RuntimeError('Prediction bytes changed')
                with Image.open(path) as image:
                    if image.mode != 'RGB' or image.size != (512, 288):
                        raise RuntimeError('Prediction must be an actual 512x288 RGB PNG')
                    picture = image.copy()
                pictures.append(picture)
                provenance.append({'panel': method, 'path': str(path), 'sha256': source['sha256']})
            selected = routes[row['id']]
            if row['predictions']['scene_predicted']['sha256'] != row['predictions']['scene_' + selected]['sha256']:
                raise RuntimeError('Displayed routed prediction is not the selected expert output')
            frame = Image.new('RGB', (1536, 640), 'white')
            draw = ImageDraw.Draw(frame)
            for panel, (picture, title) in enumerate(zip(pictures, labels)):
                x = (panel % 3) * 512
                y = (panel // 3) * 320
                if panel == 5:
                    title += ' (' + selected + ')'
                draw.text((x + 256, y + 16), title, font=small, fill='black', anchor='mm')
                frame.paste(picture, (x, y + 32))
            if index == len(rows) // 2:
                frame.save(OUT / (stem + '.jpg'), quality=95)
            video_frame = av.VideoFrame.from_ndarray(np.asarray(frame), format='rgb24')
            video_frame.pts = elapsed[index]
            video_frame.time_base = TIME_BASE
            for packet in stream.encode(video_frame):
                mux(packet)
            sources.append({'id': row['id'], 'timestamp_us': row['timestamp_us'],
                            'pts_us': elapsed[index], 'route': selected, 'panels': provenance})
        for packet in stream.encode():
            mux(packet)
    observed = []
    with av.open(str(temporary)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != (1536, 640):
                raise RuntimeError('Unexpected decoded video size')
            observed.append(Fraction(frame.pts) * frame.time_base / TIME_BASE)
        video_duration = container.duration / av.time_base
    if observed != list(map(Fraction, elapsed)):
        raise RuntimeError('Decoded frame count or timestamps differ from the source')
    temporary.replace(destination)
    receipt = {'status': 'verified', 'scene': scene, 'quality': quality, 'condition': 'multi',
               'frames': len(rows), 'duration_seconds': video_duration, 'size': [1536, 640],
               'style': 'White background, black centered method labels only; no title/time/frame-number overlays',
               'source_timestamp_intervals_us': [min(dt), max(dt)], 'last_frame_hold_us': durations[elapsed[-1]],
               'timing': 'Original relative microsecond timestamps retained; no interpolation, no smoothing, no frame duplication',
               'display': 'Six exact synchronized 512x288 panels before H264 CRF16 yuv420p presentation compression; metrics remain on original PNGs',
               'manifest_sha256': digest(manifest), 'router_manifest_sha256': digest(routes_path),
               'script_sha256': digest(__file__), 'video_sha256': digest(destination),
               'environment': {'python': sys.version, 'av': av.__version__, 'Pillow': PIL.__version__},
               'sources': sources}
    save(receipt_path, receipt)
    print(stem, 'VERIFIED', len(rows), video_duration, destination.stat().st_size, flush=True)


async def queue():
    OUT.mkdir(parents=True, exist_ok=True)
    handle = (OUT / 'render.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    semaphore = asyncio.Semaphore(2)

    async def job(scene, quality):
        async with semaphore:
            receipt_path = OUT / f'{scene}_{quality}.json'
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                if receipt['status'] != 'verified' or receipt['video_sha256'] != digest(OUT / f'{scene}_{quality}.mp4'):
                    raise RuntimeError('Existing video identity changed')
                return
            with (OUT / f'{scene}_{quality}.log').open('w') as log:
                process = await asyncio.create_subprocess_exec(sys.executable, __file__, '--scene', scene,
                    '--quality', quality, stdout=log, stderr=asyncio.subprocess.STDOUT)
                code = await process.wait()
            if code:
                raise RuntimeError(f'Video {scene}/{quality} failed; inspect its log')
    results = await asyncio.gather(*(job(s, q) for s in ['scene-0018', 'scene-0103', 'scene-0637']
                                    for q in ['30k', '5k']), return_exceptions=True)
    errors = [x for x in results if isinstance(x, BaseException)]
    if errors:
        raise RuntimeError(str(errors))
    videos = [dict(scene=s, quality=q, mp4=f'{s}_{q}.mp4', poster=f'{s}_{q}.jpg',
                   **{k: json.loads((OUT / f'{s}_{q}.json').read_text())[k] for k in ['frames', 'duration_seconds', 'video_sha256']})
              for s in ['scene-0018', 'scene-0103', 'scene-0637'] for q in ['30k', '5k']]
    save(OUT / 'index.json', {'status': 'verified', 'videos': videos})
    cards = ''.join(f'<section><h2>{v["scene"]} · {v["quality"]} · 多对象回插</h2><video controls preload="metadata" poster="{v["poster"]}" src="{v["mp4"]}"></video><p>{v["frames"]} 帧，{v["duration_seconds"]:.2f} 秒 · <a href="{v["mp4"]}">下载 MP4</a></p></section>' for v in videos)
    (OUT / 'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>场景专家视频对比</title><style>body{max-width:1540px;margin:30px auto;padding:0 16px;font-family:system-ui;background:white;color:#171717}video{width:100%;background:white}section{margin:36px 0}a{color:#155bb5}p{line-height:1.7}</style><h1>场景专家视频对比</h1><p>上排：输入、实拍 GT、原版模型。下排：统一 rank-8、统一 rank-16、场景专家。E0 为常规专家，E1 为雨湿专家。</p>' + cards + '</html>')
    print('ALL_SIX_VIDEOS_VERIFIED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene')
    parser.add_argument('--quality', choices=['30k', '5k'])
    arguments = parser.parse_args()
    if arguments.scene:
        render(arguments.scene, arguments.quality)
    else:
        asyncio.run(queue())
