"""Losslessly join the three already-reviewed 30k history comparison videos."""
from pathlib import Path
import hashlib,json,subprocess

ROOT=Path(__file__).resolve().parent
MEDIA=ROOT.parent/'seven_metrics_512x288_20261206/media'
FFMPEG='/mnt/ojc/miniconda3/envs/splatad/bin/ffmpeg'
FFPROBE='/mnt/ojc/miniconda3/envs/qwen35_vlm/bin/ffprobe'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def probe(p):
    return json.loads(subprocess.check_output([FFPROBE,'-v','error','-show_streams','-show_format','-of','json',str(p)]))

def frames(p):
    data=subprocess.check_output([FFMPEG,'-v','error','-threads','2','-i',str(p),'-map','0:v:0','-vsync','0','-f','framemd5','-']).decode()
    return [s.split(',')[-1].strip() for s in data.splitlines() if s and not s.startswith('#')]

def timestamps(p):
    data=json.loads(subprocess.check_output([FFPROBE,'-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(p)]))
    return [float(x['best_effort_timestamp_time']) for x in data['frames']]

registry={Path(x['path']).name:x for x in json.loads((MEDIA/'index.json').read_text())}
sources=[MEDIA/f'history_scene-{s}_30k.mp4' for s in ['0018','0103','0637']]
for p in sources:assert sha(p)==registry[p.name]['sha256']
info=[probe(p) for p in sources]
for item in info:
    v=item['streams'][0]
    assert (v['codec_name'],v['width'],v['height'],v['pix_fmt'])==('h264',1576,700,'yuv420p')
listing=ROOT/'sources.ffconcat'
# A short scene-boundary hold accommodates the sources' B-frame decode tails.
# Intra-scene presentation intervals remain exactly those of the source.
listing.write_text('ffconcat version 1.0\n'+''.join(f"file '{p}'\n"+(f"duration {float(i['format']['duration'])+.25:.6f}\n" if j<2 else '') for j,(p,i) in enumerate(zip(sources,info))))
target=ROOT/'历史反馈修复对比_demo.mp4'
command=[FFMPEG,'-v','warning','-y','-f','concat','-safe','0','-i',str(listing),'-map','0:v:0','-c','copy','-an','-movflags','+faststart',str(target)]
encoded=subprocess.run(command,check=True,capture_output=True,text=True)
assert 'Non-monotonic' not in encoded.stderr,encoded.stderr
expected=[]
for p in sources:expected.extend(frames(p))
actual=frames(target)
assert actual==expected,'Decoded frame sequence changed during stream copy'
final=probe(target)
presentation=timestamps(target);offset=0;timing_error=0.
assert all(b>a for a,b in zip(presentation,presentation[1:]))
for p in sources:
    pts=timestamps(p);part=presentation[offset:offset+len(pts)]
    timing_error=max(timing_error,max(abs((a-part[0])-(b-pts[0])) for a,b in zip(part,pts)))
    offset+=len(pts)
assert offset==len(presentation) and timing_error<.0001
report={'status':'passed','composition':'same-exposure 2x3 white panels; three full 30k multi test clips concatenated','methods':registry[sources[0].name]['identity']['choices'],
        'sources':[{'path':str(p),'sha256':sha(p),'duration_seconds':float(i['format']['duration'])} for p,i in zip(sources,info)],
        'video':str(target),'sha256':sha(target),'bytes':target.stat().st_size,'duration_seconds':float(final['format']['duration']),
        'frames':len(actual),'all_decoded_frames_equal_source_concatenation':True,'max_intrascene_timing_error_seconds':timing_error,
        'scene_boundary_hold_seconds':.25,'codec':'H264/avc1 yuv420p; stream copy; faststart',
        'self_rollout_B_training_result':False,'command':command}
(ROOT/'receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
(ROOT/'说明.txt').write_text('三段测试场景：0018、0103、0637；30k 重建＋多对象回插。\n上排：输入、官方 A0、微调 A0；下排：实拍 GT、官方 A3、微调 A3。\nA0 不使用历史，A3 使用此前四帧自身修复结果。场景内按原时间戳播放，场景间加入约 0.25 秒停顿；前四帧启动区间不展示。\n这是已完成的历史输入对照，不是尚未开展的 Self-Rollout B1/B2 训练结果。\n')
print(json.dumps(report,ensure_ascii=False))
