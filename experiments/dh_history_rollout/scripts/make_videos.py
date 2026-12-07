#!/usr/bin/env python3
"""Make exposure-aligned six-panel videos with timestamp-derived durations."""
import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from history_protocol import read_groups, sha256_file, atomic_json


def verify_video_timestamps(exe, path, expected_pts, log_path):
    """Decode every packet and inspect its presentation time and duration.

    imageio's count_frames_and_secs parses ffmpeg's null-output progress time,
    which uses a guessed nominal frame rate for VFR and is not video duration.
    """
    result = subprocess.run([exe,'-hide_banner','-xerror','-threads','2','-i',str(path),'-vf','showinfo',
        '-fps_mode','passthrough','-f','null','-'],capture_output=True,text=True,check=True)
    log_path.write_text(result.stderr)
    values = re.findall(r'\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([-+.\deE]+)\s+'
                        r'duration:\s*\d+\s+duration_time:([-+.\deE]+)',result.stderr)
    pts = [float(value[0]) for value in values]
    durations = [float(value[1]) for value in values]
    if len(pts) != len(expected_pts):
        raise ValueError(f'Decoded frame count mismatch: {len(pts)} != {len(expected_pts)}')
    maximum_error = max(abs(actual-expected) for actual,expected in zip(pts,expected_pts))
    if maximum_error > .0015 or any(b <= a for a,b in zip(pts,pts[1:])):
        raise ValueError(f'Presentation timestamp mismatch: maximum error {maximum_error}s')
    if not durations or any(value <= 0 for value in durations):
        raise ValueError('Decoded video has missing/zero frame durations')
    seconds = pts[-1] + durations[-1]
    if abs(seconds-(expected_pts[-1]+.001)) > .002:
        raise ValueError(f'Video duration mismatch: {seconds}s')
    return pts,durations,seconds,maximum_error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sequence', nargs='+')
    p.add_argument('--step', nargs='+', type=int)
    p.add_argument('--edit-mode', nargs='+')
    p.add_argument('--receipt-name',default='video_receipts.json',help='Per-batch receipt path relative to --output')
    a = p.parse_args()
    manifest_sha = sha256_file(a.manifest)
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    except OSError:
        font = ImageFont.load_default(size=18)
    receipts = []
    for key, rows in sorted(read_groups(a.manifest).items()):
        seq, step, mode = key
        if a.sequence and seq not in a.sequence or a.step and step not in a.step or a.edit_mode and mode not in a.edit_mode:
            continue
        dest = a.output / seq / f'step{step}' / mode
        dest.mkdir(parents=True, exist_ok=True)
        if len(rows) < 2:
            raise ValueError(f'At least two exposures are needed to derive playback timing: {key}')
        records, provenance = {}, {}
        for method in ['A0', 'A1', 'A2', 'A3']:
            src = a.predictions / seq / f'step{step}' / mode / method
            summary = json.loads((src/'summary.json').read_text())
            if not summary.get('complete', summary.get('status') == 'complete'):
                raise ValueError(f'Incomplete branch: {src}')
            header = json.loads((src/'run.json').read_text())
            if (header['manifest_sha256'] != manifest_sha or header['key'] != list(key)
                    or header['branch'] != method or summary['protocol_sha256'] != header['protocol_sha256']):
                raise ValueError(f'Branch identity mismatch: {src}')
            if header['expected_frame_indices'] != [r['frame_index'] for r in rows]:
                raise ValueError(f'Branch expects a different exposure window: {src}')
            data = [json.loads(line) for line in (src/'predictions.jsonl').open()]
            if [r['frame_index'] for r in data] != [r['frame_index'] for r in rows]:
                raise ValueError(f'Frame coverage mismatch: {src}')
            for record, row in zip(data, rows):
                for field in ['sequence_id','scene','camera','sample_data_token','timestamp_us',
                              'research_split','reconstruction_step','edit_mode']:
                    if record[field] != row[field]:
                        raise ValueError(f'Exposure identity mismatch ({field}): {src}/{row["frame_index"]}')
                if record['branch'] != method or record['protocol_sha256'] != header['protocol_sha256']:
                    raise ValueError(f'Prediction protocol/branch mismatch: {src}')
                expected = src / f'{row["frame_index"]:06d}.png'
                if Path(record['output_path']).resolve() != expected.resolve():
                    raise ValueError(f'Foreign output path: {record["output_path"]}')
            records[method] = {r['frame_index']:r for r in data}
            provenance[method] = {'protocol_sha256':header['protocol_sha256'], 'model_sha256':header['model_sha256'],
                'run_sha256':sha256_file(src/'run.json'), 'predictions_sha256':sha256_file(src/'predictions.jsonl'),
                'summary_sha256':sha256_file(src/'summary.json')}
        if len({(v['protocol_sha256'],v['model_sha256']) for v in provenance.values()}) != 1:
            raise ValueError(f'Mixed model or protocol across panels: {key}')
        deltas = [(b['timestamp_us']-c['timestamp_us'])/1e6 for c,b in zip(rows,rows[1:])]
        last_hold = statistics.median(deltas)
        durations = deltas + [last_hold]
        tmp = dest/'frames'
        tmp.mkdir(exist_ok=True)
        sources = []
        for idx, row in enumerate(rows):
            canvas = Image.new('RGB',(1536,680),(16,19,25))
            draw = ImageDraw.Draw(canvas)
            paths = [('input',row['paths']['input']),('GT',row['paths']['gt'])]
            for role in ['input','gt']:
                expected = row.get('file_sha256',{}).get(role)
                if expected is not None and sha256_file(row['paths'][role]) != expected:
                    raise ValueError(f'Source image changed: {row["paths"][role]}')
            for method in ['A0','A1','A2','A3']:
                record = records[method][row['frame_index']]
                if sha256_file(record['output_path']) != record['output_sha256']:
                    raise ValueError('Output changed after inference')
                paths.append((method,record['output_path']))
            for j,(label,path) in enumerate(paths):
                x,y=(j%3)*512,(j//3)*324
                with Image.open(path) as im:
                    canvas.paste(im.convert('RGB').resize((512,288),Image.Resampling.BILINEAR),(x,y+32))
                draw.text((x+8,y+5),label,font=font,fill='white')
            time_s=(row['timestamp_us']-rows[0]['timestamp_us'])/1e6
            count=row.get('inserted_count',len(row.get('active_instance_tokens',[])))
            text=f"{row['scene']} | {row['camera']} | {step} / {mode} | frame {row['frame_index']} | t={time_s:.3f}s | A3 feedback={max(0,idx-3)} | objects={count}"
            draw.text((8,652),text,font=font,fill='white')
            frame=tmp/f'{idx:06d}.png'; canvas.save(frame)
            sources.append(frame)
        concat=dest/'timestamps.ffconcat'
        lines=['ffconcat version 1.0']
        for frame,duration in zip(sources,durations):
            lines += [f"file 'frames/{frame.name}'",'option framerate 1000',f'duration {duration:.6f}']
        lines += [f"file 'frames/{sources[-1].name}'",'option framerate 1000']
        concat.write_text('\n'.join(lines)+'\n')
        target=dest/'comparison.mp4'
        temporary_target=dest/'comparison.tmp.mp4'
        log=dest/'encode.log'
        with log.open('w') as handle:
            subprocess.run([exe,'-y','-hide_banner','-f','concat','-safe','0','-i',str(concat),
                '-an','-c:v','libx264','-threads','4','-preset','fast','-crf','20','-pix_fmt','yuv420p',
                '-bf','0','-fps_mode','vfr','-enc_time_base','1:1000',
                '-video_track_timescale','1000000',str(temporary_target)],
                stdout=handle,stderr=subprocess.STDOUT,check=True)
        expected_pts=[(r['timestamp_us']-rows[0]['timestamp_us'])/1e6 for r in rows]+[sum(durations)]
        pts,packet_durations,seconds,maximum_error=verify_video_timestamps(
            exe,temporary_target,expected_pts,dest/'decode.log')
        frame_count=len(pts)
        temporary_target.replace(target)
        receipt={'key':list(key),'file':str(target.resolve()),'sha256':sha256_file(target),
            'physical_exposures':len(rows),'decoded_frames':frame_count,'duration_seconds':seconds,
            'exposure_span_seconds':sum(deltas),'last_frame_hold_seconds':last_hold,
            'playback':'timestamp deltas, 1ms encoder timebase; last exposure held for median delta; final duplicate is a 1ms end marker; no B-frames',
            'panels':['input','GT','A0','A1','A2','A3'],'manifest_sha256':manifest_sha,
            'exposure_timestamps_us':[r['timestamp_us'] for r in rows], 'frame_durations_seconds':durations,
            'presentation_timestamps_seconds':pts,'decoded_packet_durations_seconds':packet_durations,
            'maximum_timestamp_error_seconds':maximum_error,'end_marker_duration_seconds':packet_durations[-1],
            'method_provenance':provenance, 'video_script_sha256':sha256_file(__file__)}
        atomic_json(dest/'receipt.json',receipt);receipts.append(receipt)
        # Only intermediate contact sheets created by this script are removed.
        for frame in sources:
            frame.unlink()
        tmp.rmdir()
        print(json.dumps(receipt),flush=True)
    if not receipts:
        raise ValueError('No manifest sequence matched the requested video filters')
    atomic_json(a.output/a.receipt_name,receipts)


if __name__ == '__main__':
    main()
