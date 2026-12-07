"""Standalone scientific figures, tidy tables and source-backed Chinese results."""
import csv
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

COLORS={'production':'#2166ac','5k':'#b2182b'}


def main():
    reports=RUN/'reports';figures=reports/'figures';figures.mkdir(exist_ok=True)
    points=read_json(reports/'point_curves.json')
    choices=read_json(RUN/'audit/selection_lock.json')['experiments']
    effects=read_json(reports/'test_effects.json')
    policy=read_json(reports/'test_policy_diagnostics.json')
    semantic=read_json(reports/'semantic_sensitivity.json')
    regional=read_json(reports/'t350_regions.json')
    contrasts=read_json(reports/'A_on_B_paired_contrasts.json')
    boots={p.stem:read_json(p) for p in (RUN/'bootstrap').glob('*.json')}
    integrity=read_json(RUN/'audit/final_integrity.json');assert integrity['status']=='passed'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        fig.savefig(figures/(name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(figures/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    def line(ax,key,metric='fid',column=0):
        group=points[key];boot=boots.get(key.replace('/','_'))
        for quality,data in group.items():
            if data[metric] is None:continue
            scores=np.asarray(data[metric]);ys=scores[1:] if metric=='fid' else scores[1:,column]
            ax.plot(GRID,ys,'o-',label=quality,color=COLORS[quality])
            if boot:
                if metric=='fid':ci=np.asarray(boot['fid'][quality]['score_ci'])[:,1:]
                elif quality in boot['dino']:
                    name='score_ci' if metric=='dino' else 'common_roi_score_ci'
                    ci=np.asarray(boot['dino'][quality][name])[:,1:,column]
                else:ci=None
                if ci is not None:ax.fill_between(GRID,ci[0],ci[1],color=COLORS[quality],alpha=.13)
        ax.set_xticks(GRID);ax.set_xlabel('Timestep');ax.grid(alpha=.18);ax.legend()
        ax.set_title(key)
        ax.set_ylabel('Full-image FID (lower is better)' if metric=='fid' else
                      ('DINO-struct to GT (lower is better)' if column==0 else 'DINO-struct to input (change magnitude)'))
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax,key in zip(axes.flat,['A/val','A/test','B/val','B/test']):line(ax,key)
    fig.suptitle('Official frozen weights | 512 x 288 | one denoiser call per image/timestep')
    save(fig,'paired_fid_val_test')
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax,(metric,column) in zip(axes.flat,[('dino',0),('dino',1),('dino_common',0),('dino_common',1)]):
        line(ax,'B/test',metric,column)
        ax.set_title(('Own ROI' if metric=='dino' else 'Common ROI')+' / '+('camera GT' if column==0 else 'input'))
    save(fig,'asset_dino_test')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,key in zip(axes,['next50/all','next50/overlap','next50/independent']):line(ax,key)
    fig.suptitle('Next50: production only; independent subset contains one log')
    save(fig,'next50_fid')
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');labels=[]
    for i,(ex,key) in enumerate((e,k) for e in ('A','B') for k in ('G_prod','G_5k','G_mean')):
        value=effects[ex][key];lo,hi=boots[ex+'_test']['test_effect_ci'][key]
        # Percentile intervals can exclude the point estimate; draw endpoints directly.
        ax.plot([lo,hi],[i,i],color='#555555');ax.plot(value,i,'o',color='#2166ac')
        labels.append(ex+' / '+key)
    ax.set_yticks(range(len(labels)),labels);ax.axvline(0,color='black',lw=.8)
    ax.set_xlabel('Test FID gain vs validation-selected common timestep (positive = better)')
    ax.grid(axis='x',alpha=.2);save(fig,'test_selection_gain')
    scenes=read_json(reports/'scene_curves.json')
    for ex in ('A','B'):
        names=sorted(k for k in scenes if k.startswith(ex+'/'))
        arrays=[np.array([scenes[n][q]['fid'][1:] for n in names]) for q in ('production','5k')]
        deltas=[a-a[:,2:3] for a in arrays];limit=max(float(np.abs(a).max()) for a in deltas)
        fig,axes=plt.subplots(1,2,figsize=(10,10),layout='constrained')
        for ax,q,d in zip(axes,('production','5k'),deltas):
            im=ax.imshow(d,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
            ax.set_xticks(range(6),GRID);ax.set_yticks(range(len(names)),[n.split('/')[1] for n in names],fontsize=7)
            ax.set_title(ex+' / '+q);ax.set_xlabel('Timestep')
        fig.colorbar(im,ax=axes,label='Scene FID minus scene FID at t250')
        save(fig,'scene_fid_'+ex)
    # A tidy metric table preserves all computed groups and reference labels.
    with (reports/'curves.csv').open('w',newline='') as f:
        out=csv.writer(f);out.writerow(['group','quality','n','asset_n','scenes','logs','condition','fid','dino_camera_gt','dino_input','dino_common_camera_gt','dino_common_input'])
        for key,group in points.items():
            for quality,data in group.items():
                for j,t in enumerate(['input',*GRID]):
                    values=[]
                    for metric in ('dino','dino_common'):values+=data[metric][j] if data[metric] is not None else ['', '']
                    out.writerow([key,quality,data['n'],data['asset_n'],data['scenes'],data['logs'],t,data['fid'][j],*values])
    with (reports/'test_effects.csv').open('w',newline='') as f:
        out=csv.writer(f);out.writerow(['experiment','effect','value','ci_2.5','ci_97.5','production_choice','5k_choice','common_choice'])
        for ex in ('A','B'):
            for key in ('E_prod','E_5k','G_prod','G_5k','G_mean'):
                out.writerow([ex,key,effects[ex][key],*boots[ex+'_test']['test_effect_ci'][key],*[choices[ex][c] for c in ('a','b','c')]])
    text=['# 官方冻结权重六档时间步重评结果','',
          '生成时间：'+datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')+'。',
          '', '本轮全部代码与产物位于用户指定的新仓库；旧仓库及旧 1024×576 结果保留。官方模型全程冻结，没有训练或微调。',
          '', '## 核心结果','']
    for ex in ('A','B'):
        c=choices[ex];g=effects[ex]['G_mean'];ci=boots[ex+'_test']['test_effect_ci']['G_mean']
        if c['a']==c['b']:
            conclusion='两种质量在验证集选择同一档，因此该选择规则没有产生分质量选步收益。'
        elif ci[0]>0:conclusion='分质量选择在测试集的平均 FID 收益为正，场景重采样区间也位于零以上。'
        elif ci[1]<0:conclusion='验证集的分质量选择在测试集平均劣于共同固定档。'
        else:conclusion='两种质量的验证选择不同，但测试收益区间覆盖零，现有测试集不足以确认稳定正收益。'
        text += [f"**{ex}**：验证集 production/5k/共同档分别为 **{c['a']}/{c['b']}/{c['c']}**。测试平均收益 **{g:.4f} FID**，95% 场景重采样区间 **[{ci[0]:.4f}, {ci[1]:.4f}]**。{conclusion}",'']
    text += ['收益定义为固定共同档 FID 减去本质量验证所选档 FID，正值表示改善。测试集不重新选步。完整曲线的测试最低点仅作描述。',
             '', '![验证和测试整图 FID](figures/paired_fid_val_test.png)', '', '## 六档整图 FID↓','',
             '| 集合 | 质量 | N | 输入 | 150 | 200 | 250 | 300 | 350 | 400 | 描述性最低档 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key in ('A/val','A/test','B/val','B/test','A/all','B/all','next50/all','next50/independent'):
        for q,d in points[key].items():
            text.append('| '+ ' | '.join([key,q,str(d['n']),*[f'{v:.4f}' for v in d['fid']],str(d['lowest_timestep'])])+' |')
    text += ['', '各集合样本量不同，绝对 FID 不用于跨集合排名；本实验比较同一成员集合内的六档变化。',
             '', '## 测试集交换代价与选步收益','',
             'a 为 production 验证最优档，b 为 5k 验证最优档，c 为两种质量等权平均验证 FID 最低的共同档。E_prod=FID_prod(b)−FID_prod(a)，E_5k=FID_5k(a)−FID_5k(b)。G_prod=FID_prod(c)−FID_prod(a)，G_5k=FID_5k(c)−FID_5k(b)，G_mean 为两者均值。',
             '', '| 实验 | 指标 | 点估计 | 95% 场景重采样区间 |','|---|---|---:|---|']
    for ex in ('A','B'):
        for key in ('E_prod','E_5k','G_prod','G_5k','G_mean'):
            lo,hi=boots[ex+'_test']['test_effect_ci'][key]
            text.append(f'| {ex} | {key} | {effects[ex][key]:.5f} | [{lo:.5f}, {hi:.5f}] |')
    text += ['', '相同档位相减产生的零值及 [0,0] 区间是结构性零，不能解释为六个时间步等价。',
             '', '| 实验 | 分质量策略相对共同档的相对收益 | 相对 250 的平均 FID 收益 | 相对输入的平均 FID 收益 |',
             '|---|---:|---:|---:|']
    for ex,d in policy.items():
        text.append(f"| {ex} | {d['relative_gain_vs_common_percent']:.3f}% | {d['gain_vs250']:.5f} | {d['gain_vs_input']:.5f} |")
    text += ['', '相对百分比的分母为两质量在共同固定档的等权平均测试 FID；原始分数及配对区间见 `test_policy_diagnostics.json`。',
             '', '| 实验 | 质量 | t=a | t=b | t=c | t=250 | 输入 |','|---|---|---:|---:|---:|---:|---:|']
    for ex,d in policy.items():
        for q,table in d['score_table'].items():text.append('| '+' | '.join([ex,q,*[f'{table[k]:.5f}' for k in ('a','b','c','250','input')]])+' |')
    text += ['', '![选择收益](figures/test_selection_gain.png)', '', '## 资产 DINO-struct 距离↓','',
             '以下为 B 测试集，同一组共同有效资产。相同质量内 input、六档预测与 GT 使用同框；另报两质量支持并集的共同 ROI。对输入的距离表示结构改动幅度，不单独作为对实拍质量的判定。',
             '', '| ROI | 质量 | 参照 | 输入 | 150 | 200 | 250 | 300 | 350 | 400 |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for metric in ('dino','dino_common'):
        for q,d in points['B/test'].items():
            for col,ref in enumerate(('camera GT','composite input')):
                text.append('| '+' | '.join([metric,q,ref,*[f'{v[col]:.6f}' for v in d[metric]]])+' |')
    text += ['', '![资产距离](figures/asset_dino_test.png)', '', '## 场景稳定性与外部补充','',
             '按场景有放回抽样 1,000 次，每次重新计算集合 FID；两质量、六档和 GT 共享抽样权重。重复 GT 保留记录权重，协方差使用 N−1。下表是六档成为最低 FID 的比例，不是逐图准确率。',
             '', '| 集合 | 质量 | 场景数 | log 数 | 150 | 200 | 250 | 300 | 350 | 400 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key in ('A_all','B_all','A_test','B_test','next50_all','next50_independent'):
        b=boots[key]
        for q,d in b['fid'].items():text.append('| '+' | '.join([key,q,str(b['scenes']),str(b['logs']),*[f'{v:.1%}' for v in d['minimum_share']]])+' |')
    text += ['', 'Next50 共 3,768 条 production 记录，其中 3,398 条的 log 与主实验重叠；独立部分仅 370 条、2 个场景、1 个 log。它可以提供补充观察，不能据此宣称跨 log 的广泛泛化。夜间仅 1 场景/1 log；逐场景曲线另存 scene_curves.json，互斥场景类型分支另立协议。',
             '', '场景重采样的最低频率不是“真实最优概率”。主测试集只有 4 个场景、4 个 log；验证集为 4 场景、3 个 log。验证集场景间可能共享 log，区间不自动代表独立 log 层面的推断。',
             '', '![Next50](figures/next50_fid.png)', '', '## 匹配对照、区域和语义敏感性','',
             'A_on_B 逐条沿用 B 的曝光和变体重复权重。下表为测试集 B 减 A_on_B 的整图 FID，表示同成员下加入回插任务后的差值；两者共享每次场景重采样。',
             '', '| 质量 | 输入差值 | t350 差值 | t350 差值 95% 区间 |','|---|---:|---:|---|']
    for q,d in contrasts['test'].items():
        lo,hi=np.asarray(d['fid_B_minus_A_on_B_ci'])[:,5]
        text.append(f"| {q} | {d['fid_B_minus_A_on_B'][0]:.5f} | {d['fid_B_minus_A_on_B'][5]:.5f} | [{lo:.5f}, {hi:.5f}] |")
    text += ['', 't=350 区域诊断使用 B 每质量共同有效的 6,450 条记录。同一行的四种整图条件共享 GT 与成员；资产裁剪 FID 单独列出。',
             '', '| 质量 | 全图输入 | 全图修复 | 仅框内拼回 | 仅框外拼回 | 资产输入 FID | 资产 t350 FID |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for q,d in regional.items():text.append('| '+' | '.join([q,*[f'{v:.5f}' for v in d['whole_fid']],*[f'{v:.5f}' for v in d['asset_fid']]])+' |')
    text += ['', 'B 的原语义问题标签共 610 条，其中 train 529、val 81、test 0；主结果全部保留。仅按既有标签形成清洁子集，不按新分数删样本；正式选择锁保持不变。',
             '', '| 清洁验证子集 | N | 描述性最低档 | 最低 FID |','|---|---:|---:|---:|']
    for q,d in semantic['clean_curves']['val'].items():text.append(f"| {q} | {d['n']} | {d['lowest_timestep']} | {min(d['fid'][1:]):.5f} |")
    text += ['', '测试集没有上述标签，因此清洁测试子集与原测试集相同，不能将其视为额外独立验证。',
             '', '## 固定视觉样例','', '样例取自全量前的预检，随后补齐配对质量；六档像素均已与正式输出 RGB 哈希核对。它们用于展示和复查，不是按最终得分挑选的最佳例子。',
             '', '![固定样例](figures/fixed_examples.png)', '', '## 实验设置与覆盖','',
             f"完整性审计通过：{integrity['records']:,} 条版本记录，{integrity['verified_dit_calls']:,} 次逐图逐档 DiT 前向；没有缺失记录，log 划分未发现泄漏。",
             '', 'A 每质量 16,002 条；B 每质量 6,464 条，资产共同有效 6,450 条；Next50 3,768 条，资产有效 1,383 条。A 不包含可用于本项指标的编辑资产框。A_on_B 按 B 成员及重复次数重加权 A，结果保存在完整曲线表。',
             '', 'production 与 5k 来自两个发布版本，渲染入口代码和捕获缓存可能不同。结果反映发布重建版本的差异，不能单独归因于同一优化轨迹的训练步数。',
             '', '推理宽 512、高 288，无历史输入。BF16 sigma=t/1000；六档为 150/200/250/300/350/400。每图编码一次，逐档一次去噪/DiT 并解码。官方权重 SHA256 为 `6e65e9ec33019a49f7f0d15f81f5e089c2527e131bd5339d6a14f9b3531db524`。',
             '', '评分使用 Python 3.10.20、PyTorch 2.7.1、torchvision 0.22.1、NumPy 1.26.4、Pillow 11.1.0。整图 FID 为指定 Inception pool3 2048 维、299×299 双线性预处理；DINO 为指定 ViT-B/8 最后一层 key 的 token 自相似矩阵 MSE，包含 CLS。',
             '', '## 核对范围与保存策略','',
             '原 FID 源码已在本机找到，哈希与同学记录一致；两份指标权重哈希吻合。六档适配器与本仓库原模型 forward 在小样本上像素一致；独立 FID 实现、原 DINO 结构图和真实特征加权 FID 均已核对。详细误差在 audit/ 下。',
             '', '没有收到同学原始 PNG/特征，因此不能声称复现了同学测试集的绝对分数。我们的原图预处理明确冻结为 Pillow RGB/LANCZOS 缩放至 512×288；各自测试集和样本量必须随分数一起注明。',
             '', '保留每条记录的完整精度特征、两个参照的 DINO 值、裁剪与输入身份、输出 RGB 哈希、调用校验及固定样例 PNG。因现有磁盘空间有限，没有保留全部预测 PNG；RGB 哈希不能恢复图片，其他图片可由冻结代码和权重重新推理。',
             '', '新两阶段/微调权重另立基准，不纳入这张官方冻结权重结果表。',
             '', '## 交付文件','',
             '- `curves.csv` / `point_curves.json`：全部质量、数据划分和 A_on_B 曲线。',
             '- `test_effects.csv` / `test_effects.json`：固定验证选择的交换代价、收益及区间。',
             '- `scene_curves.json` / `per_record_dino_preferences.json`：逐场景曲线与逐记录结构偏好描述。',
             '- `t350_regions.json`：同成员框内/框外拼回与资产 FID。',
             '- `../bootstrap/`：1,000 次场景抽样权重、每次指标和区间。',
             '- `../audit/final_integrity.json`、`../protocol.json`：完整性与方法身份。',
             '- 仓库根目录 `复现运行指南.md`：已验证的环境、运行和恢复命令。','']
    (reports/'实验结果报告.md').write_text('\n'.join(text))
    save_json(reports/'artifact_manifest.json',{str(p.relative_to(RUN)):sha(p) for p in reports.rglob('*') if p.is_file() and p.name!='artifact_manifest.json'})
    print('REPORT_COMPLETE',reports/'实验结果报告.md',flush=True)


if __name__=='__main__':main()
