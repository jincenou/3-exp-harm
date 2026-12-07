#!/usr/bin/env python3
"""Build an offline, white-background reading package from verified PNG evidence."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import html
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/visual_failure_review_v1'
OUT = ROOT / 'exports/视觉问题_Mac离线查看_v1'
CASES = [
    dict(id='people', title='人物形体丢失', status='明确的内容保真失败',
         where='scene-0018 · 5k · 末帧230（视频第231帧）',
         finding='输入中仍可辨认的左侧人物，修复后头、躯干和腿部大部分融入墙面，留下局部痕迹。30k同一曝光能保留人物。',
         control='仅缩放不会造成这一变化；无回插版本也出现。A0同样出现，因此不能全部归因于历史反馈。',
         images=[('day_review/0018_pedestrian_5k.png','01_人物_5k对照.png','5k：原输入、仅缩放、GT与修复结果'),
                 ('day_review/0018_pedestrian_30k.png','01_人物_30k对照.png','30k：同一曝光的人物仍被保留'),
                 ('day_review/0018_pedestrian_5k_none_control.png','01_人物_无回插控制.png','无回插控制'),
                 ('day_review/0018_pedestrian_5k_neighbors.png','01_人物_连续帧.png','连续226–230帧；人物在228–230进入紧裁剪区域')]),
    dict(id='rails', title='细结构被重画', status='明确的结构改变',
         where='scene-1081 · 30k · 帧117（视频第118帧）· 夜间训练域展示',
         finding='细棕色横杆在A3中变成宽灰色护栏，A0/A2仍保留细杆。结果更连续，并不保证结构正确。',
         control='仅缩放保留细杆；该区域编辑掩码为零，无回插版本同样出现。连续115–119帧保持这种错误外观，尚不能据此说错误持续增长。',
         images=[('wet_night_review/scene-1081_30000_117_vegetation.png','02_护栏_缩放控制.png','同一位置：细杆与宽灰护栏'),
                 ('wet_night_review/rail_30000_multi_allmethods.png','02_护栏_全部方法.png','A0–A3全部方法'),
                 ('wet_night_review/rail_30000_none_allmethods.png','02_护栏_无回插控制.png','无回插控制'),
                 ('wet_night_review/rail_adjacent_115_119.png','02_护栏_连续五帧.png','连续115–119帧')]),
    dict(id='seam', title='颜色接缝没有修干净', status='原有伪影残留',
         where='scene-1081 · 30k · 帧117 · 夜间训练域展示',
         finding='车辆后方原有的青灰色矩形区域，在修复后仍留下近直线的色调边界。',
         control='接缝在输入中已经存在，应描述为修复不充分，而非模型新制造的色块。',
         images=[('wet_night_review/scene-1081_30000_117_road_patch.png','03_颜色接缝.png','车后路面：平滑之后仍有色块边界')]),
    dict(id='shadow', title='暗部与阴影被加深', status='外观变化明确，正确性待判',
         where='scene-1081 · 30k · 末帧234 · 夜间训练域展示',
         finding='A3的车底及邻近路面比A0/A1更暗，深色区域更集中。',
         control='回插车辆与GT的灯光、眩光及外观不同，目前不能仅凭这组图判定哪种阴影物理上正确。',
         images=[('wet_night_review/scene-1081_30000_234_car_shadow.png','04_暗部与阴影.png','车底和邻近路面亮度变化')]),
    dict(id='detail', title='高频细节恢复不足', status='区别恢复不足与额外抹除',
         where='scene-0103 / scene-0637 / scene-0018 · 固定中段与末帧',
         finding='路面颗粒、湿路细碎反射、雨棚细梁等仍明显少于GT，画面呈现较平整的外观。',
         control='不少细节在重建输入中已经缺失。输出比GT平滑不能单独证明模型额外抹掉了输入中已有的真实纹理；部分区域还被模型补回了纹理。',
         images=[('day_review/0103_road_30k.png','05_细节_道路30k.png','路面细节与双黄线：30k'),
                 ('day_review/0103_road_5k.png','05_细节_道路5k.png','同一曝光的5k输入'),
                 ('wet_night_review/scene-0637_30000_117_wet_road.png','05_细节_湿路.png','湿路细碎反射'),
                 ('day_review/0018_canopy_5k.png','05_细节_雨棚.png','雨棚细梁与窗格')]),
]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT/'images').mkdir()
    assets=[]
    for case in CASES:
        records=[]
        for rel,name,caption in case['images']:
            src=SOURCE/rel;dst=OUT/'images'/name
            shutil.copyfile(src,dst)
            sha=hashlib.sha256(src.read_bytes()).hexdigest()
            assert hashlib.sha256(dst.read_bytes()).hexdigest()==sha
            assets.append({'source':str(src),'file':str(dst.relative_to(OUT)), 'sha256':sha})
            records.append({'file':str(dst.relative_to(OUT)), 'caption':caption})
        case['images']=records
    def figure(rec):
        path=html.escape(rec['file'],quote=True); caption=html.escape(rec['caption'])
        return f'<figure><a href="{path}" target="_blank" rel="noopener" aria-label="查看原图：{caption}"><img src="{path}" alt="{caption}"></a><figcaption>{caption} · <a href="{path}" download>保存PNG</a></figcaption></figure>'
    sections=[]
    for i,c in enumerate(CASES,1):
        sections.append(f'<section id="{c["id"]}"><div class="eyebrow">{i:02d} · {c["status"]}</div><h2>{c["title"]}</h2><p class="where">{c["where"]}</p><p>{c["finding"]}</p><p class="note">{c["control"]}</p>{figure(c["images"][0])}')
        if len(c['images'])>1:
            sections.append('<details><summary>展开补充对照与连续帧</summary>'+''.join(figure(r) for r in c['images'][1:])+'</details>')
        sections.append('<a class="back" href="#top">回到目录 ↑</a></section>')
    nav=''.join(f'<a href="#{c["id"]}"><span>{i:02d}</span>{c["title"]}</a>' for i,c in enumerate(CASES,1))
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth;scrollbar-color:#bac4cf #fff}body{margin:0;background:#fff;color:#20272f;font:17px/1.75 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}main{max-width:1420px;padding:44px clamp(16px,4vw,48px);margin:auto}h1{font-size:clamp(26px,4vw,42px);line-height:1.25;margin:8px 0 18px}h2{font-size:27px;line-height:1.4;margin:6px 0}p{max-width:1050px;margin:12px 0}.eyebrow,.where{color:#536474;font-size:14px}.eyebrow{font-weight:650;letter-spacing:.07em}a{color:#215f8b;text-underline-offset:4px}a:focus-visible,summary:focus-visible{outline:3px solid #d49b21;outline-offset:4px}nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:12px;margin:28px 0}nav a{padding:15px;border:1px solid #d7e0e7;border-radius:8px;text-decoration:none;font-weight:600;background:#fff}nav a:hover{border-color:#215f8b;background:#f4f8fb}nav span{display:block;font-size:13px;font-weight:400;color:#536474}.legend{padding:16px 20px;border-left:3px solid #215f8b;background:#f5f8fa;font-size:15px}section{padding:35px 0;border-top:1px solid #d7e0e7;scroll-margin-top:18px}.note{font-size:15px;color:#536474}figure{margin:22px 0;max-width:100%}img{width:100%;height:auto;display:block;border:1px solid #e7ecef;background:#fff}figcaption{font-size:14px;color:#536474;margin-top:7px}summary{padding:12px 16px;background:#f5f8fa;border:1px solid #d7e0e7;border-radius:6px;cursor:pointer;font-size:15px;color:#215f8b}details[open] summary{border-color:#215f8b}.back{display:inline-block;font-size:14px;margin-top:15px}footer{font-size:14px;color:#536474;border-top:1px solid #d7e0e7;padding-top:25px}.fail{border:2px solid #b23737;padding:12px}.error{color:#a52222;font-size:14px}@media(max-width:640px){main{padding-top:25px}body{font-size:16px}nav{grid-template-columns:1fr}h2{font-size:23px}figure{margin:16px 0}}@media print{nav,.back,summary{display:none}section{break-before:page}details{display:block}body{font-size:12px}main{padding:0}}'''
    doc='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DiffusionHarmonizer · 五类视觉问题</title><style>'+css+'</style></head><body><main id="top"><div class="eyebrow">DiffusionHarmonizer · 原始PNG复查 · 2026-12-03</div><h1>五类视觉问题与对照证据</h1><p>从画面是否清楚，进一步检查内容、结构和光照是否保真。</p><p class="note">共14张局部对照图。点击图片可查看原图；下方可展开无回插和连续帧对照。所有内容可离线阅读。</p><nav aria-label="问题目录">'+nav+'</nav><div class="legend"><strong>怎么看：</strong>原输入是待修复重建图；“仅缩放往返”不经过模型；GT是真实相机图像。A0无历史，A1真实历史，A2原输入历史，A3自身修复历史。本轮使用同一官方权重进行推理。图中帧号从0开始，视频显示帧数需加1。</div>'+''.join(sections)+'<footer><p>这是选定案例的视觉诊断，不代表发生率。所有PNG沿用已核验的原分辨率裁剪，未锐化、调色或生成编辑。夜间scene-1081单独作为训练域展示。</p><p>外部参考（联网时可打开）：<a href="https://github.com/NVIDIA/harmonizer/issues/5" target="_blank" rel="noopener">色调/阴影复现反馈 #5</a> · <a href="https://github.com/NVIDIA/harmonizer/issues/3" target="_blank" rel="noopener">时序抖动反馈 #3</a> · <a href="https://arxiv.org/html/2602.24096v2#S4.SS3" target="_blank" rel="noopener">论文训练损失消融</a></p></footer></main><script>document.querySelectorAll("img").forEach(img=>{img.addEventListener("error",()=>{const p=document.createElement("p");p.className="error";p.textContent="图片未加载，请保持 images 文件夹与本页在同一目录后重新打开。";img.parentElement.parentElement.append(p);});});</script></body></html>'
    (OUT/'打开查看.html').write_text(doc,encoding='utf-8')
    text='DiffusionHarmonizer 五类视觉问题\n\n在Mac上：下载ZIP后双击解压，再双击“打开查看.html”，用Safari或Chrome打开。\n请保留images文件夹。也可直接在访达中选PNG按空格预览。无需安装软件或运行命令。\n\n'
    for i,c in enumerate(CASES,1):
        text+=f'{i}. {c["title"]}\n{c["where"]}\n{c["finding"]}\n{c["control"]}\n\n'
    (OUT/'先看这里.txt').write_text(text,encoding='utf-8-sig')
    data={'cases':CASES,'case_count':len(CASES),'images':len(assets),'generated_utc':datetime.now(timezone.utc).isoformat()}
    (OUT/'summary_stats.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    receipt={'status':'generated','output':str(OUT),'assets':assets,'cases':len(CASES),'images':len(assets),'source_images_byte_identical':True}
    (ROOT/'audit/visual_mac_pack_v1_sources.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='assets'},ensure_ascii=False))


if __name__=='__main__':main()
