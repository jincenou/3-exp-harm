"""Add source-backed interpretation and bundle reviewable results/configuration."""
import json
from pathlib import Path
import shutil
import zipfile

from core_metrics import ROOT,save,sha


def main():
    report=ROOT/'reports/shared_v1'
    raw=(report/'统一评测阶段报告.md').read_text()
    def metrics(name):return json.loads((ROOT/'results'/f'{name}_step30000_multi/core_summary.json').read_text())['metrics']
    routed=metrics('scene_routed');common=metrics('scene_G_continue');fixed=metrics('moe_B1');shared=metrics('moe_B2');independent=metrics('moe_B3')
    interpretation=(
        '\n同一条件专家家族中，条件判断路由相对共同 LoRA 继续训练，'
        f"FID变化{routed['FID']-common['FID']:+.2f}、FVD变化{routed['FVD']-common['FVD']:+.2f}，"
        f"LPIPS变化{routed['LPIPS']-common['LPIPS']:+.5f}。前两项改善，感知配对误差略升。\n"
        '同一双专家家族中，共享空间门控、独立空间门控相对固定混合，'
        f"FID分别变化{shared['FID']-fixed['FID']:+.2f}、{independent['FID']-fixed['FID']:+.2f}，"
        f"LPIPS分别变化{shared['LPIPS']-fixed['LPIPS']:+.5f}、{independent['LPIPS']-fixed['LPIPS']:+.5f}，"
        f"FVD分别变化{shared['FVD']-fixed['FVD']:+.2f}、{independent['FVD']-fixed['FVD']:+.2f}。"
        '这说明单帧感知质量与视频分布距离之间存在权衡，尚不能用FVD单独证明时序一致性改善。\n'
        '现阶段还不能判断哪种方法主要改善资产和谐化、时序一致性或几何保持：对应局部、时序和几何指标仍未完成。\n'
        '视觉复查显示，新权重在选定人物、车辆位置出现虚化、低对比和细纹，且A0也存在；夜间细杆位置则避免了原官方A3的宽护栏外观。'
        '具体截图、观察范围与推理分辨率说明见“视觉复查说明.md”。\n')
    final=report/'统一评测与结果解读.md';final.write_text(raw+interpretation,encoding='utf-8')
    directory=ROOT/'exports/统一评测_阶段结果与复查';directory.mkdir(exist_ok=False)
    for p in report.iterdir():
        if p.is_file():shutil.copyfile(p,directory/p.name)
    visual=ROOT/'exports/训练基线_原问题位置复查'
    shutil.copytree(visual,directory/'原问题位置复查')
    configuration=directory/'复现配置';configuration.mkdir()
    for name in ['core_metrics_v1.json','aggregation_v1.json','existing_adapters_v2.json']:
        shutil.copyfile(ROOT/'configs'/name,configuration/name)
    for name in ['common_long_test_candidate_v1.jsonl','common_clips16_v1.jsonl','clip_audit_v1.json']:
        shutil.copyfile(ROOT/'data'/name,configuration/name)
    shutil.copyfile(ROOT/'任务口径.md',configuration/'任务口径.md')
    shutil.copyfile(ROOT/'七项指标核查.md',configuration/'七项指标核查.md')
    shutil.copyfile(ROOT/'audit/adapter_runtime_v2.json',configuration/'adapter_runtime_v2.json')
    sources=directory/'完整精度汇总';sources.mkdir()
    for path in sorted((ROOT/'results').glob('*/core_summary.json')):
        shutil.copyfile(path,sources/(path.parent.name+'.json'))
    (directory/'先看这里.txt').write_text(
        '先打开“统一评测与结果解读.md”，或用Excel/Numbers查看 core_table_full_precision.csv。\n'
        '当前只有FID、FVD、LPIPS完成；四项待定义指标为空值，不代表零分。\n'
        '两幅PNG/PDF为历史差距和扰动传播曲线。原问题位置复查目录可离线打开HTML。\n'
        '视频另外打包在“训练基线_历史对照_Mac下载.zip”。\n'
        '配置内原始数据路径指向服务器；完整图像、特征、逐帧结果及运行日志继续保存在服务器统一评测目录。\n',encoding='utf-8-sig')
    files=sorted(p for p in directory.rglob('*') if p.is_file())
    archive=ROOT/'exports/统一评测_阶段结果与复查.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,arcname=str(p.relative_to(directory.parent)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC failure')
    save(ROOT/'audit/shared_results_delivery_v1.json',dict(status='partial_three_of_seven_metrics',
        archive=str(archive),archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        final_report=str(final),final_report_sha256=sha(final),source_report_sha256=sha(report/'统一评测阶段报告.md'),
        packaging_code_sha256=sha(__file__),files={str(p.relative_to(directory)):sha(p) for p in files},
        missing_metrics=['FID-A*','DINO','Temporal','Geometry'],formal_self_rollout_training_started=False))
    print(json.dumps({'status':'packaged','archive':str(archive),'bytes':archive.stat().st_size},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
