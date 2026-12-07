"""CPU six-panel/VFR integration check using artificial exposures only."""
from pathlib import Path
import json
import re
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image

import make_videos
from history_protocol import atomic_json, canonical_sha, sha256_file


def main():
    root = Path('cache/synthetic_video_integration').resolve()
    root.mkdir(parents=True, exist_ok=True)
    sequence = 'synthetic_nonuniform_timestamps'
    timestamps = [1_000_000 + x for x in [0,71300,200100,283500,500200,620400,711500,860900]]
    colors = [(220,20,20),(20,220,20),(20,20,220),(220,220,20),(220,20,220),(20,220,220)]
    rows=[]
    for i,timestamp in enumerate(timestamps):
        paths={}
        for role,color in [('input',colors[0]),('gt',colors[1])]:
            p=root/f'{role}_{i}.png'
            Image.new('RGB',(160,90),color).save(p)
            paths[role]=str(p)
        paths['target']=paths['input'];paths['masks']={}
        rows.append(dict(sequence_id=sequence,frame_index=i,scene='synthetic_scene',camera='SYNTHETIC',
            log_token='synthetic_log',sample_data_token=f'synthetic_{i}',timestamp_us=timestamp,
            research_split='train',reconstruction_step=5000,edit_mode='none',paths=paths,
            gap_before='sequence_start' if i==0 else 'adjacent_sample_data_next',inserted_count=0,
            file_sha256={role:sha256_file(paths[role]) for role in ['input','gt']}))
    manifest=root/'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    protocol_sha=canonical_sha({'fixture':'synthetic_video_test'})
    predictions=root/'predictions'
    for index,method in enumerate(['A0','A1','A2','A3']):
        directory=predictions/sequence/'step5000'/'none'/method
        directory.mkdir(parents=True,exist_ok=True)
        records=[]
        for row in rows:
            p=directory/f'{row["frame_index"]:06d}.png'
            Image.new('RGB',(160,90),colors[index+2]).save(p)
            records.append({**row,'branch':method,'output_path':str(p),'output_sha256':sha256_file(p),
                'protocol_sha256':protocol_sha})
        (directory/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        atomic_json(directory/'run.json',dict(manifest_sha256=sha256_file(manifest),key=[sequence,5000,'none'],
            branch=method,protocol_sha256=protocol_sha,model_sha256='synthetic_no_model',expected_frame_indices=list(range(8))))
        atomic_json(directory/'summary.json',dict(status='complete',protocol_sha256=protocol_sha))
    argv=['make_videos.py','--manifest',str(manifest),'--predictions',str(predictions),'--output',str(root/'videos')]
    sys.argv=argv
    make_videos.main()
    video=root/'videos'/sequence/'step5000'/'none'/'comparison.mp4'
    receipt=json.loads(video.with_name('receipt.json').read_text())
    assert receipt['physical_exposures']==8 and receipt['decoded_frames']==9
    assert receipt['panels']==['input','GT','A0','A1','A2','A3']
    # Inspect every presentation timestamp, not just a rounded container duration.
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    probe=subprocess.run([exe,'-hide_banner','-i',str(video),'-vf','showinfo','-f','null','-'],capture_output=True,text=True,check=True)
    pts=[float(v) for v in re.findall(r'\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([-+.\deE]+)',probe.stderr)]
    expected=[(t-timestamps[0])/1e6 for t in timestamps]+[sum(receipt['frame_durations_seconds'])]
    assert len(pts)==9,(pts,probe.stderr)
    assert max(abs(a-b) for a,b in zip(pts,expected))<=.0015,(pts,expected)
    reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24',output_params=['-vsync','0'])
    metadata=next(reader)
    first=np.frombuffer(next(reader),np.uint8).reshape(680,1536,3)
    observed=[]
    for j,color in enumerate(colors):
        pixel=first[(j//3)*324+32+144,(j%3)*512+256].astype(int)
        assert np.max(abs(pixel-np.array(color)))<=8,(j,pixel,color)
        observed.append(pixel.tolist())
    reader.close()
    # Same frame_index with another exposure token must fail before encoding.
    journal=predictions/sequence/'step5000'/'none'/'A1'/'predictions.jsonl'
    original=journal.read_text();changed=[json.loads(x) for x in original.splitlines()]
    changed[3]['sample_data_token']='wrong_exposure_same_index'
    journal.write_text(''.join(json.dumps(r)+'\n' for r in changed))
    rejected=False
    try:
        sys.argv=argv
        make_videos.main()
    except ValueError as error:
        rejected='Exposure identity mismatch' in str(error)
    finally:
        journal.write_text(original)
    assert rejected,'Exposure misalignment was not rejected'
    atomic_json(root/'test_receipt.json',dict(passed=True,synthetic_only=True,physical_exposures=8,
        decoded_frames=9,presentation_timestamps=pts,expected_timestamps=expected,
        maximum_timestamp_error_seconds=max(abs(a-b) for a,b in zip(pts,expected)),
        panel_center_rgb=observed,misaligned_exposure_rejected=rejected,
        video=str(video),video_sha256=sha256_file(video)))
    print(json.dumps(json.loads((root/'test_receipt.json').read_text())))


if __name__=='__main__':
    main()
