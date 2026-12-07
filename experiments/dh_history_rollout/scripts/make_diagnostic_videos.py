#!/usr/bin/env python3
"""Timestamp-aligned local-perturbation videos and immutable history witnesses.

Displays input, clean, perturbed, and absolute RGB difference at a fixed 8x
gain. The rectangle on current frames is an image-coordinate reference only;
the actual intervention was applied to one earlier history image.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from history_protocol import atomic_json, read_groups, sha256_file
from make_videos import verify_video_timestamps


DIFFERENCE_GAIN = 8
PANEL_SIZE = (512, 288)
CANVAS_SIZE = (1024, 744)


def read_json(path):
    return json.loads(Path(path).read_text())


def checked_rgb(path, expected_sha=None):
    path = Path(path)
    actual = sha256_file(path)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f'Image SHA mismatch: {path}')
    with Image.open(path) as image:
        image.load()
        if image.mode != 'RGB':
            raise ValueError(f'Expected an RGB image: {path}')
        return image.copy(), actual


def load_branch(base, method, key, all_rows, manifest_sha):
    directory = base / method
    header, summary = read_json(directory/'run.json'), read_json(directory/'summary.json')
    if summary.get('status') != 'complete':
        raise ValueError(f'Incomplete diagnostic branch: {directory}')
    if header['manifest_sha256'] != manifest_sha or header['key'] != list(key) or header['branch'] != method:
        raise ValueError(f'Diagnostic branch identity mismatch: {directory}')
    if summary['protocol_sha256'] != header['protocol_sha256']:
        raise ValueError(f'Diagnostic summary protocol mismatch: {directory}')
    if method == 'clean' and summary.get('a3_bitwise_mismatch_positions') != []:
        raise ValueError('Clean branch has not passed bitwise equivalence with A3')
    rows = all_rows[header['start_position']:header['end_position_exclusive']]
    if header['expected_frame_indices'] != [r['frame_index'] for r in rows]:
        raise ValueError(f'Diagnostic window does not match physical exposures: {directory}')
    data = [json.loads(line) for line in (directory/'predictions.jsonl').read_text().splitlines() if line.strip()]
    if [r['frame_index'] for r in data] != header['expected_frame_indices']:
        raise ValueError(f'Diagnostic prediction coverage mismatch: {directory}')
    for record, row in zip(data, rows):
        for field in ['sequence_id','scene','camera','log_token','sample_data_token','timestamp_us',
                      'research_split','reconstruction_step','edit_mode']:
            if record[field] != row[field]:
                raise ValueError(f'Diagnostic exposure identity mismatch ({field}): {directory}/{row["frame_index"]}')
        if record['branch'] != method or record['protocol_sha256'] != header['protocol_sha256']:
            raise ValueError(f'Diagnostic record protocol mismatch: {directory}')
        if Path(record['output_path']).resolve() != (directory/f'{row["frame_index"]:06d}.png').resolve():
            raise ValueError('Diagnostic record points outside its own branch')
    provenance = {name+'_sha256': sha256_file(directory/name) for name in ['run.json','summary.json','predictions.jsonl']}
    provenance.update(protocol_sha256=header['protocol_sha256'],model_sha256=header['model_sha256'])
    return header, data, rows, provenance


def check_intervention(base, header, first_record, all_rows):
    """Verify that the witnessed edit is exactly the registered local RGB edit."""
    path = base/'perturb'/'perturbation.json'
    info = read_json(path)
    parameters = header['diagnostics']
    fork, lag = header['start_position'], int(parameters['history_lag'])
    if info['fork_position'] != fork or info['source_lag'] != lag:
        raise ValueError('Perturbation source time differs from registered intervention')
    if info['first_position_original_image_absent'] != fork + 5 - lag:
        raise ValueError('Perturbation cache-exit metadata is inconsistent')
    source_meta = header['initial_history'][-lag]
    source_path = Path(source_meta['path'])
    source_row = all_rows[fork-lag]
    if source_path.resolve() != (base/'A3'/f'{source_row["frame_index"]:06d}.png').resolve():
        raise ValueError('Intervention source is not the declared A3 history exposure')
    if Path(info['source']).resolve() != source_path.resolve():
        raise ValueError('Intervention source path mismatch')
    destination = base/'perturb'/'history_seed'/f'lag{lag}.png'
    if Path(info['destination']).resolve() != destination.resolve():
        raise ValueError('Intervention seed path mismatch')
    reference = first_record['history'][lag-1]
    if Path(reference['path']).resolve() != destination.resolve():
        raise ValueError('First perturbed prediction did not consume the edited history at its registered lag')
    original, original_sha = checked_rgb(source_path, source_meta['sha256'])
    edited, edited_sha = checked_rgb(destination, reference['sha256'])
    if original.size != edited.size:
        raise ValueError('Intervention changed the history dimensions')
    width,height = original.size
    x0,y0,x1,y1 = parameters['region_xyxy']
    box = [math.floor(x0*width),math.floor(y0*height),math.ceil(x1*width),math.ceil(y1*height)]
    if info['box_xyxy_pixels'] != box or info['delta_rgb_8bit'] != parameters['delta_rgb_8bit']:
        raise ValueError('Intervention region or amplitude differs from preregistration')
    expected = np.array(original,dtype=np.int16)
    expected[box[1]:box[3],box[0]:box[2]] += np.array(parameters['delta_rgb_8bit'],dtype=np.int16)
    expected = np.clip(expected,0,255).astype(np.uint8)
    if not np.array_equal(expected,np.asarray(edited)):
        raise ValueError('Edited history is not the exact registered RGB perturbation')
    return original, edited, {**info,'original_sha256':original_sha,'edited_sha256':edited_sha,
        'metadata_sha256':sha256_file(path),'source_frame_index':source_row['frame_index'],
        'source_sample_data_token':source_row['sample_data_token'],'source_timestamp_us':source_row['timestamp_us'],
        'region_xyxy_normalized':parameters['region_xyxy'],'verified_exact_local_edit':True}


def draw_panel(canvas,image,index,label,font,box=None):
    x,y = (index%2)*512,(index//2)*330
    thumb = image.resize(PANEL_SIZE,Image.Resampling.BILINEAR)
    if box is not None:
        rectangle = [round(box[0]*512),round(box[1]*288),round(box[2]*512),round(box[3]*288)]
        ImageDraw.Draw(thumb).rectangle(rectangle,outline=(255,220,40),width=2)
    canvas.paste(thumb,(x,y+32))
    ImageDraw.Draw(canvas).text((x+8,y+5),label,font=font,fill='white')


def history_witness(destination, original, edited, info, font):
    canvas = Image.new('RGB',CANVAS_SIZE,(16,19,25))
    box = info['region_xyxy_normalized']
    draw_panel(canvas,original,0,'Original A3 history',font,box)
    draw_panel(canvas,edited,1,'Perturbed history (actual injected image)',font,box)
    pixels = tuple(info['box_xyxy_pixels'])
    draw_panel(canvas,original.crop(pixels),2,'Original local patch (enlarged)',font)
    draw_panel(canvas,edited.crop(pixels),3,'Perturbed local patch (enlarged)',font)
    draw = ImageDraw.Draw(canvas)
    draw.text((8,662),f"Injection: history t-{info['source_lag']} | source frame {info['source_frame_index']} | delta RGB8={info['delta_rgb_8bit']}",font=font,fill='white')
    draw.text((8,688),'Yellow rectangle marks the actual edited history region. Crop colors are not amplified.',font=font,fill=(255,220,40))
    draw.text((8,714),'Full images and enlarged crops come from the exact PNG files consumed by the model.',font=font,fill='white')
    canvas.save(destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sequence',nargs='+')
    parser.add_argument('--step',nargs='+',type=int)
    parser.add_argument('--edit-mode',nargs='+')
    parser.add_argument('--receipt-name',default='diagnostic_video_receipts.json',help='Per-batch receipt path relative to --output')
    args=parser.parse_args()
    manifest_sha=sha256_file(args.manifest)
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    try:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    except OSError:
        font=ImageFont.load_default(size=17)
    receipts=[]
    for key,all_rows in sorted(read_groups(args.manifest).items()):
        seq,step,edit=key
        if ((args.sequence and seq not in args.sequence) or (args.step and step not in args.step)
                or (args.edit_mode and edit not in args.edit_mode)):
            continue
        base=args.predictions/seq/f'step{step}'/edit
        ch,clean,rows,cp=load_branch(base,'clean',key,all_rows,manifest_sha)
        ph,perturbed,other,pp=load_branch(base,'perturb',key,all_rows,manifest_sha)
        for field in ['protocol_sha256','model_sha256','start_position','end_position_exclusive',
                      'expected_frame_indices','initial_history','diagnostics']:
            if ch[field] != ph[field]:
                raise ValueError(f'Clean/perturbed branches do not share {field}')
        if len(rows)<2:
            raise ValueError('At least two diagnostic exposures are needed for playback')
        original,edited,info=check_intervention(base,ph,perturbed[0],all_rows)
        dest=args.output/seq/f'step{step}'/edit
        dest.mkdir(parents=True,exist_ok=True)
        witness=dest/'history_intervention.png'
        history_witness(witness,original,edited,info,font)
        tmp=dest/'frames';tmp.mkdir(exist_ok=True)
        frames=[]
        annotations=[]
        for index,(row,cr,pr) in enumerate(zip(rows,clean,perturbed)):
            input_image,_=checked_rgb(row['paths']['input'],row.get('file_sha256',{}).get('input'))
            clean_image,_=checked_rgb(cr['output_path'],cr['output_sha256'])
            perturbed_image,_=checked_rgb(pr['output_path'],pr['output_sha256'])
            if clean_image.size!=perturbed_image.size or input_image.size!=clean_image.size:
                raise ValueError('Aligned diagnostic images have inconsistent dimensions')
            absolute=np.abs(np.array(perturbed_image,dtype=np.int16)-np.array(clean_image,dtype=np.int16))
            difference=Image.fromarray(np.minimum(absolute*DIFFERENCE_GAIN,255).astype(np.uint8))
            canvas=Image.new('RGB',CANVAS_SIZE,(16,19,25))
            for j,(image,label) in enumerate([(input_image,'Current input'),(clean_image,'Clean rollout'),
                    (perturbed_image,'Perturbed rollout'),(difference,f'|perturbed - clean| x{DIFFERENCE_GAIN} (fixed RGB gain)')]):
                draw_panel(canvas,image,j,label,font,info['region_xyxy_normalized'])
            lag=index
            position=ph['start_position']+index
            exited=position>=info['first_position_original_image_absent']
            elapsed=(row['timestamp_us']-all_rows[0]['timestamp_us'])/1e6
            state='original perturbed history LEFT the 4-frame queue' if exited else 'original perturbed history still IN the 4-frame queue'
            draw=ImageDraw.Draw(canvas)
            draw.text((8,660),f"{row['scene']} | step {step}/{edit} | frame {row['frame_index']} | t={elapsed:.3f}s | lag={lag}",font=font,fill='white')
            draw.text((8,685),state,font=font,fill=(100,230,160) if exited else (255,200,90))
            draw.text((8,710),f"Injected in history t-{info['source_lag']}; current yellow box = same image coordinates only, NOT a warped ROI.",font=font,fill=(255,220,40))
            frame=tmp/f'{index:06d}.png';canvas.save(frame);frames.append(frame)
            annotations.append({'frame_index':row['frame_index'],'sample_data_token':row['sample_data_token'],
                'timestamp_us':row['timestamp_us'],'elapsed_from_sequence_start_seconds':elapsed,'lag_since_fork':lag,
                'original_history_has_left_cache':exited,'clean_output_sha256':cr['output_sha256'],
                'perturbed_output_sha256':pr['output_sha256']})
        deltas=[(b['timestamp_us']-a['timestamp_us'])/1e6 for a,b in zip(rows,rows[1:])]
        last_hold=statistics.median(deltas);durations=deltas+[last_hold]
        concat=dest/'timestamps.ffconcat'
        lines=['ffconcat version 1.0']
        for frame,duration in zip(frames,durations):
            lines.extend([f"file 'frames/{frame.name}'",'option framerate 1000',f'duration {duration:.6f}'])
        lines.extend([f"file 'frames/{frames[-1].name}'",'option framerate 1000'])
        concat.write_text('\n'.join(lines)+'\n')
        target=dest/'diagnostic.mp4';temporary=dest/'diagnostic.tmp.mp4'
        with (dest/'encode.log').open('w') as log:
            subprocess.run([exe,'-y','-hide_banner','-f','concat','-safe','0','-i',str(concat),'-an',
                '-c:v','libx264','-threads','4','-preset','fast','-crf','20','-pix_fmt','yuv420p',
                '-bf','0','-fps_mode','vfr','-enc_time_base','1:1000','-video_track_timescale','1000000',str(temporary)],
                stdout=log,stderr=subprocess.STDOUT,check=True)
        expected_pts=[(r['timestamp_us']-rows[0]['timestamp_us'])/1e6 for r in rows]+[sum(durations)]
        pts,packet_durations,seconds,maximum_error=verify_video_timestamps(exe,temporary,expected_pts,dest/'decode.log')
        temporary.replace(target)
        receipt={'key':list(key),'file':str(target.resolve()),'sha256':sha256_file(target),
            'manifest_sha256':manifest_sha,'physical_exposures':len(rows),'decoded_frames':len(pts),
            'duration_seconds':seconds,'last_frame_hold_seconds':last_hold,'end_marker_duration_seconds':packet_durations[-1],
            'presentation_timestamps_seconds':pts,'decoded_packet_durations_seconds':packet_durations,
            'maximum_timestamp_error_seconds':maximum_error,'playback':'actual timestamp differences, 1ms encoder timebase, final 1ms duplicate end marker',
            'panels':['input','clean','perturb','absolute_RGB_difference'],
            'difference_display':{'gain':DIFFERENCE_GAIN,'range':'uint8 RGB abs difference multiplied by 8 and clamped to [0,255]',
                'computation_resolution':'native saved RGB output, then BILINEAR downsample to 512x288','adaptive_scaling':False},
            'overlay':'normalized registered rectangle on current images is only a fixed image-coordinate reference, not motion-warped ROI',
            'intervention':info,'history_witness':{'file':str(witness.resolve()),'sha256':sha256_file(witness)},
            'annotations':annotations,'method_provenance':{'clean':cp,'perturb':pp},
            'video_script_sha256':sha256_file(__file__),'timestamp_verifier_sha256':sha256_file(Path(__file__).with_name('make_videos.py'))}
        atomic_json(dest/'receipt.json',receipt);receipts.append(receipt)
        for frame in frames:
            frame.unlink()
        tmp.rmdir()
        print(json.dumps({'key':list(key),'file':str(target),'physical_exposures':len(rows),
            'duration_seconds':seconds,'maximum_timestamp_error_seconds':maximum_error}),flush=True)
    if not receipts:
        raise ValueError('No manifest sequences matched diagnostic-video filters')
    atomic_json(args.output/args.receipt_name,receipts)


if __name__=='__main__':
    main()
