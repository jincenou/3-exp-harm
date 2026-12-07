#!/usr/bin/env python3
"""Check the final download copy against the already-audited white media."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'exports/presentation_white_v1'
TARGET = ROOT/'exports/presentation_white_download_v1'
OUTPUT = ROOT/'audit/white_media_download_independent'


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text())


def framehash(exe, path):
    command = [exe,'-v','error','-xerror','-threads','2','-i',str(path),
        '-map','0:v:0','-an','-pix_fmt','rgb24','-c:v','rawvideo',
        '-fps_mode','passthrough','-enc_time_base:v','1:1000000',
        '-f','framehash','-hash','sha256','-']
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    lines = [line for line in result.stdout.splitlines() if line and not line.startswith('#')]
    assert lines
    return result.stdout, lines


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_audit = read(ROOT/'audit/white_media_v1_independent/receipt.json')
    assert source_audit['complete'] and source_audit['status'] == 'passed'
    compatibility_path = ROOT/'audit/white_media_compatibility_v1/receipt.json'
    compatibility = read(compatibility_path)
    assert compatibility['complete'] and compatibility['status'] == 'passed'
    compatibility_files = {row['file']:row for row in compatibility['files']}
    source_files = {str(p.relative_to(SOURCE)):p for p in SOURCE.rglob('*') if p.is_file()}
    target_files = {str(p.relative_to(TARGET)):p for p in TARGET.rglob('*') if p.is_file()}
    assert set(source_files) == set(target_files)
    assert set(target_files) == set(compatibility_files)
    assert len(target_files) == 31
    assert sum(p.suffix == '.mp4' for p in target_files.values()) == 11
    assert sum(p.suffix == '.png' for p in target_files.values()) == 19
    checked = []
    for name, path in sorted(target_files.items()):
        source_digest = sha(source_files[name]);target_digest = sha(path)
        assert source_digest == compatibility_files[name]['source_sha256']
        assert target_digest == compatibility_files[name]['output_sha256']
        if path.suffix != '.mp4':
            assert source_digest == target_digest
        checked.append({'file':name,'source_sha256':source_digest,'target_sha256':target_digest,
            'byte_identical':source_digest == target_digest})
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    headers = []
    for name,path in sorted(target_files.items()):
        if path.suffix != '.mp4':continue
        result = subprocess.run([exe,'-hide_banner','-loglevel','info','-i',str(path),
            '-map','0:v:0','-c:v','copy','-bsf:v','trace_headers','-frames:v','1',
            '-f','null','-'],capture_output=True,text=True,check=True)
        level = [int(x) for x in re.findall(r'\blevel_idc\s+\S+\s*=\s*(\d+)',result.stderr)]
        scale = [int(x) for x in re.findall(r'\btime_scale\s+\S+\s*=\s*(\d+)',result.stderr)]
        fixed = [int(x) for x in re.findall(r'\bfixed_frame_rate_flag\s+\S+\s*=\s*(\d+)',result.stderr)]
        ticks = [int(x) for x in re.findall(r'\bnum_units_in_tick\s+\S+\s*=\s*(\d+)',result.stderr)]
        assert level and max(level) <= 40, (name,level)
        assert scale and ticks and set(scale)=={48} and set(ticks)=={1}, (name,scale,ticks)
        assert fixed and set(fixed)=={0}, (name,fixed)
        headers.append({'file':name,'level_idc':sorted(set(level)),
            'time_scale':48,'num_units_in_tick':1,'fixed_frame_rate_flag':0})
    samples = ['01_主要对比/scene-0103_30k_六图对比.mp4','02_扰动传播/scene-0637_5k_扰动传播.mp4']
    sample_checks = []
    for name in samples:
        old_text,old_lines=framehash(exe,source_files[name])
        new_text,new_lines=framehash(exe,target_files[name])
        assert old_lines == new_lines, name
        stem=Path(name).stem
        (OUTPUT/f'{stem}.original.framehash').write_text(old_text)
        (OUTPUT/f'{stem}.download.framehash').write_text(new_text)
        sample_checks.append({'file':name,'frames':len(old_lines),
            'every_rgb_frame_and_pts_and_duration_identical':True,
            'frame_lines_sha256':hashlib.sha256(('\n'.join(new_lines)+'\n').encode()).hexdigest()})
    result={'complete':True,'status':'passed','updated_utc':datetime.now(timezone.utc).isoformat(),
        'files_checked':31,'videos_checked':11,'png_images_byte_identical':19,'text_files_byte_identical':1,
        'headers':headers,'independent_full_frame_samples':sample_checks,'files':checked,
        'compatibility_receipt_sha256':sha(compatibility_path),'audit_script_sha256':sha(Path(__file__))}
    (OUTPUT/'receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['complete','status','files_checked','videos_checked','png_images_byte_identical','text_files_byte_identical','independent_full_frame_samples']},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
