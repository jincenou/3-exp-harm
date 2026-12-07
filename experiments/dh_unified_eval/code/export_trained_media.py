"""Reuse the verified white media layout for the new trained-baseline outputs."""
import html
import json
from pathlib import Path
import sys
import time
import zipfile

from core_metrics import ROOT, save, sha

HISTORY=ROOT.parent/'dh_history_rollout'
BASELINE=HISTORY/'trained_baseline'


def main():
    audit=BASELINE/'audit/long_inference_verification_v1.json'
    began=time.monotonic()
    while not audit.exists():
        if time.monotonic()-began>7200:raise TimeoutError('Inference verification has not finished')
        time.sleep(15)
    checked=json.loads(audit.read_text())
    if checked.get('status')!='passed':raise ValueError('Only verified inference may be exported')
    sys.path.insert(0,str(HISTORY/'scripts'))
    import export_white_media as reused
    reused.ROOT=BASELINE
    reused.MANIFEST=BASELINE/'data/accepted_long_frames_v1.jsonl'
    output=ROOT/'exports/训练基线_历史对照_白底视频图片'
    work=ROOT/'audit/trained_white_media_v1'
    saved_argv=sys.argv
    sys.argv=[str(Path(reused.__file__)),'--output',str(output),'--work',str(work)]
    try:reused.main()
    finally:sys.argv=saved_argv
    receipt=json.loads((work/'receipt.json').read_text())
    if not receipt['complete'] or receipt['videos']!=11:raise ValueError('Incomplete media export')
    description=(
        '本包使用你提供的 model_3000.pkl，推理分辨率统一为 1024×576。\n'
        '主要对比：三个测试场景、5k/30k 两种重建质量、回插版本。夜间 scene-1081 单独展示。\n'
        '六图顺序：待修复输入、真实图像、A0 无历史、A1 真实历史、A2 原输入历史、A3 自身历史。\n'
        '扰动视频只将一张历史图局部加亮；差异面板放大 8 倍，不能当作原始画面。\n'
        '图像没有锐化、调色或生成编辑。视频用于查看，指标从原始 PNG 计算。\n'
        '在 Mac 上解压后打开“打开查看.html”，也可以直接用播放器打开 MP4。\n')
    (output/'先看这里.txt').write_text(description,encoding='utf-8-sig')
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>训练基线 · 历史对照</title><style>body{max-width:1200px;margin:32px auto;padding:0 20px;background:white;color:#20252b;font:16px/1.65 -apple-system,BlinkMacSystemFont,sans-serif}video,img{width:100%;display:block;background:white}section{margin:32px 0;border-top:1px solid #ddd;padding-top:16px}a{color:#245f8d}</style><body><h1>训练基线 · 历史对照</h1><p>model_3000.pkl · 白底视频与图片 · 可离线查看</p><p>输入 / GT / A0 无历史 / A1 真实历史 / A2 原输入历史 / A3 自身历史</p>']
    for record in sorted(receipt['jobs'],key=lambda r:r['package_file']):
        rel=record['package_file'];name=Path(rel).stem
        parts.append(f'<section><h2>{html.escape(name)}</h2><video controls preload="none" src="{html.escape(rel,quote=True)}"></video><p><a href="{html.escape(rel,quote=True)}" download>保存视频</a></p></section>')
    parts.append('<p>夜间序列只作展示。查看 <a href="先看这里.txt">简要说明</a>。中段与末帧 PNG 位于“04_对照图片”文件夹。</p></body></html>')
    (output/'打开查看.html').write_text(''.join(parts),encoding='utf-8')
    output.parent.mkdir(exist_ok=True)
    archive=output.parent/'训练基线_历史对照_视频图片.zip'
    if archive.exists():raise FileExistsError(archive)
    files=sorted(p for p in output.rglob('*') if p.is_file())
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_STORED) as z:
        for p in files:z.write(p,arcname=str(p.relative_to(output.parent)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('ZIP verification failed')
    save(ROOT/'audit/trained_media_delivery_v1.json',dict(status='packaged',archive=str(archive),
        archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,files=len(files),
        videos=11,stills=16,intervention_images=3,
        inference_verification_sha256=sha(audit),export_receipt_sha256=sha(work/'receipt.json'),
        reused_export_code_sha256=sha(reused.__file__),wrapper_sha256=sha(__file__),
        model_sha256='602630df64d5d7efae9357a1f41afea14d1fef5f360a3ecf86a6e693b5fe940c',
        note='Output root redirected to trained baseline; original white renderer and timestamp checks reused'))
    print(json.dumps({'status':'packaged','archive':str(archive),'files':len(files)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
