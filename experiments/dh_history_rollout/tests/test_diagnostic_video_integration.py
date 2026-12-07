"""CPU causal-runner and diagnostic-video integration on artificial images."""
import argparse
import json
from pathlib import Path
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image

import make_diagnostic_videos
from history_protocol import atomic_json, sha256_file
from run_inference import run_branch


def main():
    root=Path('cache/synthetic_diagnostic_video').resolve();root.mkdir(parents=True,exist_ok=True)
    rows=[];time_us=1_000_000
    intervals=[71300,128800,83400,216700,120200,91100,149400]
    y,x=np.mgrid[:90,:160]
    for i in range(24):
        if i:
            time_us+=intervals[(i-1)%len(intervals)]
        values=np.stack(((x+i)%180+20,(y+i)%170+30,np.full_like(x,90+i)),-1).astype(np.uint8)
        path=root/f'input_{i:06d}.png';Image.fromarray(values).save(path)
        rows.append(dict(sequence_id='synthetic_diagnostic',frame_index=i,scene='synthetic_scene',log_token='synthetic_log',
            camera='SYNTHETIC',sample_data_token=f'token_{i}',timestamp_us=time_us,research_split='train',
            reconstruction_step=5000,edit_mode='none',paths={'input':str(path),'target':str(path),'gt':str(path),'masks':{}},
            file_sha256={'input':sha256_file(path)},gap_before='sequence_start' if i==0 else 'adjacent_sample_data_next'))
    manifest=root/'manifest.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    protocol={'inference':{'seed':42},'diagnostics':{'restart_fraction':.5,'perturb_fraction':1/3,'history_lag':1,
        'region_xyxy':[.4,.4,.6,.6],'delta_rgb_8bit':[8,8,8],'minimum_followup_frames':12,'followup_frames':12}}
    args=argparse.Namespace(output_root=root/'predictions',model_path=root/'synthetic_model.pkl',model_sha256='synthetic_only',max_frames=None)
    runtime={'upstream_model_source_sha256':'synthetic_CPU_blending_predictor'}

    def synthetic_predict(row,references):
        with Image.open(row['paths']['input']) as image:
            result=image.convert('RGB')
        for reference in references:
            with Image.open(reference) as image:
                result=Image.blend(result,image.convert('RGB'),.5)
        return result,{'original_size':[160,90],'seconds':0.0}

    key=('synthetic_diagnostic',5000,'none')
    for branch in ['A3','clean','sham','perturb']:
        run_branch(args,protocol,sha256_file(manifest),key,rows,branch,synthetic_predict,runtime)
    argv=['make_diagnostic_videos.py','--manifest',str(manifest),'--predictions',str(args.output_root),'--output',str(root/'videos')]
    sys.argv=argv;make_diagnostic_videos.main()
    dest=root/'videos'/'synthetic_diagnostic'/'step5000'/'none'
    receipt=json.loads((dest/'receipt.json').read_text())
    assert receipt['physical_exposures']==12 and receipt['decoded_frames']==13
    assert receipt['difference_display']['gain']==8 and not receipt['difference_display']['adaptive_scaling']
    assert receipt['maximum_timestamp_error_seconds']<=.0015
    annotations=receipt['annotations']
    assert [r['lag_since_fork'] for r in annotations]==list(range(12))
    assert [r['original_history_has_left_cache'] for r in annotations]==[False]*4+[True]*8
    assert receipt['intervention']['source_frame_index']==7
    assert receipt['intervention']['verified_exact_local_edit']
    assert Path(receipt['history_witness']['file']).is_file()
    # Verify the gain from the decoded difference panel's interior pixel,
    # away from yellow overlay edges and encoder text.
    reader=imageio_ffmpeg.read_frames(str(dest/'diagnostic.mp4'),pix_fmt='rgb24',output_params=['-vsync','0'])
    metadata=next(reader)
    for _ in range(4):
        decoded=np.frombuffer(next(reader),np.uint8).reshape(744,1024,3)
    reader.close()
    first=annotations[3]['frame_index'];base=args.output_root/'synthetic_diagnostic'/'step5000'/'none'
    a=np.asarray(Image.open(base/'clean'/f'{first:06d}.png')).astype(np.int16)
    b=np.asarray(Image.open(base/'perturb'/f'{first:06d}.png')).astype(np.int16)
    difference=Image.fromarray(np.minimum(np.abs(a-b)*8,255).astype(np.uint8)).resize((512,288),Image.Resampling.BILINEAR)
    expected=np.array(difference)[144,256].astype(int)
    actual=decoded[330+32+144,512+256].astype(int)
    assert expected.max()>0,'Gain check must use a visible nonzero difference'
    assert np.max(abs(expected-actual))<=8,(expected,actual)
    # Tampering outside the registered history patch must be rejected even if
    # an operator also updates the recorded seed hash.
    seed=base/'perturb'/'history_seed'/'lag1.png';original_seed=seed.read_bytes()
    journal=base/'perturb'/'predictions.jsonl';original_journal=journal.read_text()
    image=Image.open(seed).convert('RGB');image.putpixel((0,0),(0,0,0));image.save(seed)
    records=[json.loads(line) for line in original_journal.splitlines()]
    records[0]['history'][0]['sha256']=sha256_file(seed)
    journal.write_text(''.join(json.dumps(r)+'\n' for r in records))
    rejected=False
    try:
        sys.argv=argv;make_diagnostic_videos.main()
    except ValueError as error:
        rejected='not the exact registered RGB perturbation' in str(error)
    finally:
        seed.write_bytes(original_seed);journal.write_text(original_journal)
    assert rejected,'Nonlocal history alteration was not rejected'
    result=dict(passed=True,synthetic_only=True,physical_exposures=12,decoded_frames=13,
        maximum_timestamp_error_seconds=receipt['maximum_timestamp_error_seconds'],
        gain=8,difference_panel_expected_rgb=expected.tolist(),difference_panel_decoded_rgb=actual.tolist(),
        cache_exit_lag=4,nonlocal_history_tampering_rejected=rejected,
        video=str(dest/'diagnostic.mp4'),witness=receipt['history_witness']['file'])
    atomic_json(root/'test_receipt.json',result);print(json.dumps(result))


if __name__=='__main__':
    main()
