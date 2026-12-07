"""Create one browsable workspace, with categorized links to frozen source files."""
import hashlib
import json
import os
from pathlib import Path

BASE=Path('/mnt/ojc/workplace2')
HERE=Path(__file__).parent
OUT=BASE/'实验总目录'
OUT.mkdir(exist_ok=True)
links=[]

def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.read_text()==text, f'Refuse to replace existing content: {path}'
    else:
        path.write_text(text)

def link(path,target):
    target=BASE/target
    assert target.exists(), f'Missing canonical target: {target}'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink():
        assert path.resolve()==target.resolve()
    else:
        assert not path.exists(), path
        path.symlink_to(os.path.relpath(target,path.parent),target_is_directory=target.is_dir())
    links.append({'entry':str(path.relative_to(OUT)),'source':str(target.relative_to(BASE))})

def category(name):
    n=name.lower()
    if n.startswith(('test_', 'check_', 'verify_', 'probe_', 'inspect_', 'smoke', 'preflight')) or n in {'final_integrity.py','fid_integrity.py','audit.py','provenance.py','freeze.py'}:
        return '06_核验与工程诊断'
    if any(x in n for x in ['plot','render_selected','visual','media','package','review','make_video','make_webm','build_report','make_delivery','build_shared_report']):
        return '05_展示与交付'
    if any(x in n for x in ['metric','analy','fid','fvd','aggregate','summar','evaluate','report_metrics']):
        return '04_指标与统计'
    if any(x in n for x in ['data','pairs','manifest','inventory','feature','cluster','assign','routing','prepare','ledger','build_external']):
        return '02_数据与划分'
    if any(x in n for x in ['train','launch','queue','jobs','continue','finish','status','watch','prefill','pause','accelerate']):
        return '03_训练与任务调度'
    return '01_模型与推理基础'

lines={
 '01_时间步': {
  'purpose':'冻结同一 DiffusionHarmonizer，比较时间步、重建质量与场景条件；动态选步尚不是已训练模块。',
  'projects':[('原始七点扫描','dh_tau/code'),('配对重建质量','dh_quality_shift/code'),
              ('场景时间步','dh_scene_tau/code'),('场景FID补测','dh_scene_tau/fid/code')],
  'items':{
   '02_数据与配置/配对曝光清单':'dh_quality_shift/manifests',
   '02_数据与配置/场景实验协议.json':'dh_scene_tau/audit/protocol.json',
   '02_数据与配置/FID协议.json':'dh_scene_tau/fid/audit/protocol.json',
   '03_权重/官方权重':'dh_tau/checkpoints/nvidia',
   '04_结果与报告/配对质量实验.md':'dh_quality_shift/实验结果报告.md',
   '04_结果与报告/场景类型时间步.md':'dh_scene_tau/reports/场景类型时间步分析.md',
   '04_结果与报告/场景曲线与统计':'dh_scene_tau/reports',
   '04_结果与报告/场景FID统计':'dh_scene_tau/fid/reports',
   '04_结果与报告/原始实验.md':'dh_tau/最终实验报告.md',
   '05_最终展示/原始实验交互页面':'dh_tau/review/20261202_tau_v2_fid/page',
   '05_最终展示/场景精选对照':'dh_scene_tau/review/selected',
   '05_最终展示/质量差异精选图片':'dh_quality_shift/review/presentation_media_20261203/时间步实验_图片对照',
   '06_后续任务/按组员协议重评交接.md':'unified_harmonization_eval/新对话交接_时间步实验按组员协议重评_20261204.md'}},
 '02_多专家与条件分支': {
  'purpose':'包含早期空间双专家、整图条件专家和后续秩级混合研究。后续研究的工程测试不计作正式训练结果。',
  'projects':[('空间双专家','dh_moe/code'),('整图条件专家','dh_scene/code'),
              ('秩级混合研究','dh_moe_research/code'),('场景专家调研','dh_scene_research/code')],
  'items':{
   '02_数据与配置/空间专家划分及审计':'dh_moe/audit',
   '02_数据与配置/条件专家划分':'dh_scene/data',
   '02_数据与配置/条件专家配置':'dh_scene/configs',
   '03_权重/空间_B1_final.pt':'dh_moe/runs/B1/final.pt',
   '03_权重/空间_B2_final.pt':'dh_moe/runs/B2/final.pt',
   '03_权重/空间_B3_final.pt':'dh_moe/runs/B3/final.pt',
   '03_权重/条件_G_final.pt':'dh_scene/runs/G/final.pt',
   '03_权重/条件_G_continue_final.pt':'dh_scene/runs/G_continue/final.pt',
   '03_权重/条件_E0_final.pt':'dh_scene/runs/E0/final.pt',
   '03_权重/条件_E1_final.pt':'dh_scene/runs/E1/final.pt',
   '04_结果与报告/空间专家结论.md':'dh_moe/results/结论.md',
   '04_结果与报告/空间专家完整结果':'dh_moe/results',
   '04_结果与报告/条件专家最终测试':'dh_scene/reports/analysis/test/final',
   '04_结果与报告/条件专家FID_FVD':'dh_scene/reports/distribution',
   '05_最终展示/空间专家精选':'dh_moe/results/fixed',
   '05_最终展示/条件专家审片':'dh_scene/reports/review',
   '06_后续研究/秩级混合调研.md':'dh_moe_research/调研与迁移.md',
   '06_后续研究/场景专家协议.md':'dh_scene_research/下一轮协议.md'}},
 '03_历史反馈': {
  'purpose':'保留官方权重及新训练基线的历史来源、滚动反馈、重启和扰动复测。正式 Self-Rollout S1/B1/B2 尚无训练完成权重。',
  'projects':[('历史推理与分析','dh_history_rollout/scripts'),('SelfRollout准备','dh_history_rollout/b_experiment/code'),
              ('历史协议测试','dh_history_rollout/tests')],
  'items':{
   '02_数据与配置/原实验协议':'dh_history_rollout/configs',
   '02_数据与配置/新基线协议':'dh_history_rollout/trained_baseline/configs',
   '02_数据与配置/新基线曝光清单':'dh_history_rollout/trained_baseline/data',
   '02_数据与配置/SelfRollout准备数据':'dh_history_rollout/b_experiment/data',
   '03_权重/官方权重':'dh_history_rollout/checkpoints/nvidia',
   '03_权重/新基线加载与身份记录':'dh_history_rollout/trained_baseline/audit',
   '04_结果与报告/原实验结果.md':'dh_history_rollout/reports/历史误差实验结果.md',
   '04_结果与报告/原实验完整指标':'dh_history_rollout/reports/metrics_long_v2',
   '04_结果与报告/实例诊断.md':'dh_history_rollout/reports/实例区域诊断结果.md',
   '04_结果与报告/新基线复测状态.md':'dh_history_rollout/trained_baseline/执行状态.md',
   '05_最终展示/最终交互页面':'dh_history_rollout/review/final_v1/page',
   '05_最终展示/原基线Mac视频图片':'dh_history_rollout/exports/presentation_white_download_v1',
   '05_最终展示/视觉问题精选':'dh_history_rollout/exports/视觉问题_Mac离线查看_v1',
   '06_后续任务/SelfRollout状态.md':'dh_history_rollout/b_experiment/执行状态.md'}},
 '04_统一评测': {
  'purpose':'跨实验共同复测产物，与新一轮按组员协议重评的交接分开保存；已有结果不自动等同于七项指标已全部完成。',
  'projects':[('已有统一评测','dh_unified_eval/code'),('组员协议调研工具','unified_harmonization_eval/code')],
  'items':{
   '02_数据与配置/已执行配置':'dh_unified_eval/configs',
   '02_数据与配置/已执行样本清单':'dh_unified_eval/data',
   '03_结果与报告/完整精度结果':'dh_unified_eval/reports/shared_v1',
   '03_结果与报告/执行状态.md':'dh_unified_eval/执行状态.md',
   '04_最终展示/新基线Mac视频图片':'dh_unified_eval/exports/训练基线_历史对照_Mac',
   '04_最终展示/原问题位置复查':'dh_unified_eval/exports/训练基线_原问题位置复查',
   '05_下一轮整理/三条实验与新基线任务.md':'unified_harmonization_eval/三条实验统一与新基线评测任务_20261204.md',
   '05_下一轮整理/时间步重评交接.md':'unified_harmonization_eval/新对话交接_时间步实验按组员协议重评_20261204.md',
   '05_下一轮整理/组员协议调研':'unified_harmonization_eval/task_description'}}
}

project_code_counts={}
for line, spec in lines.items():
    root=OUT/line
    root.mkdir(exist_ok=True)
    overview=[f'# {line[3:]}\n',spec['purpose']+'\n',
              '代码按用途分类，文件均指向原始源码。数据、权重、报告也采用链接，不再复制一套。运行命令沿用各原项目的复现说明。\n',
              '| 代码分组 | 原始目录 | 文件数 |\n|---|---|---:|']
    for label, relative in spec['projects']:
        source=BASE/relative
        assert source.is_dir(),source
        rows=[]
        for p in sorted(source.iterdir()):
            if p.is_file() and p.suffix in {'.py','.cjs','.mjs','.js','.sh'}:
                cat=category(p.name)
                entry=root/'01_代码'/label/cat/p.name
                link(entry,str(p.relative_to(BASE)))
                rows.append((cat,p.name))
        project_code_counts[relative]=len(rows)
        code_index=[f'# {label}\n',f'原目录：`{source}`。分类入口使用符号链接，内容和哈希不变。\n',
                    '| 用途 | 文件 |\n|---|---|']
        code_index.extend(f'| {cat[3:]} | [{name}]({cat}/{name}) |' for cat,name in sorted(rows))
        write(root/'01_代码'/label/'README.md','\n'.join(code_index)+'\n')
        overview.append(f'| [{label}](01_代码/{label}/README.md) | `{relative}` | {len(rows)} |')
    overview.append('\n| 资料入口 | 保存位置 |\n|---|---|')
    for entry,relative in spec['items'].items():
        link(root/entry,relative)
        overview.append(f'| [{entry}]({entry}) | `{relative}` |')
    write(root/'README.md','\n'.join(overview)+'\n')

write(OUT/'README.md', '''# 三条实验的统一目录入口

整理日期：2026-12-04 UTC。

| 实验线 | 入口 | 内容 |
|---|---|---|
| 时间步 | [01_时间步](01_时间步/README.md) | 原始扫描、production/5k 配对质量、场景类型及 FID 补测 |
| 多专家与条件分支 | [02_多专家与条件分支](02_多专家与条件分支/README.md) | 空间双专家、整图专家、后续秩级混合研究 |
| 历史反馈 | [03_历史反馈](03_历史反馈/README.md) | 官方/新基线历史来源、滚动误差、重启和扰动；Self-Rollout 准备 |
| 公共评测 | [04_统一评测](04_统一评测/README.md) | 已执行共同复测、完整精度结果、下一轮组员协议交接 |

每条实验线把代码、数据与配置、权重、结果、最终展示分开。代码进一步按模型/推理、数据、训练/调度、指标/统计、展示/交付、核验/诊断分类。

这些入口是指向唯一原文件的符号链接，不产生新的代码或数据副本。已完成实验的脚本路径、源码哈希和结果引用保持不变；不要再复制原项目创建同名备份。运行脚本请采用原项目复现文档的命令。

原始数据集、GT、模型权重、正式预测、逐样本指标、划分和配置、完整负结果均保留。后续统一评测还需正式输出，因此它们不属于可随意删除的展示图片。当前整理不代表三个实验已统一权重、样本和七项指标。

中间展示、ZIP、测试临时数据和 Python 字节码已按清单清理。下载最终展示时使用各入口对应的原始目录；如需 ZIP，再按需打包，避免长期保存重复包。

清理记录见 [清理报告](../unified_harmonization_eval/cleanup_20261204/清理报告.md)。原先交付回执记录的是交付当时状态，其中旧版展示和 ZIP 的存在性已由本次清理记录更新。
''')
(HERE/'organization.json').write_text(json.dumps({'entry':str(OUT),'links':links,'code_groups':project_code_counts},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'entry':str(OUT),'links':len(links),'source_files':sum(project_code_counts.values()),'code_groups':len(project_code_counts)},ensure_ascii=False))
