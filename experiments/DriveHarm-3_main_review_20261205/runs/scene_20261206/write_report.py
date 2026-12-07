"""Render the completed experiment from full-precision, already audited results."""
from pathlib import Path
from harmonizer_eval.common import read_json


def main():
    root = Path('runs/scene_20261206')
    if read_json(root / 'audit/computation_complete.json')['status'] != 'passed':
        raise RuntimeError('Full computation must finish first')
    native = read_json(root / 'reports/test_specialization.json')
    shared = read_json(root / 'seven/evaluation/metrics_summary.json')['groups']
    metrics = ['FID', 'FVD', 'FID-A*', 'LPIPS', 'DINO', 'Temporal', 'Geometry']
    digits = [2, 2, 2, 5, 5, 5, 3]
    labels = {'A0': '官方 Harmonizer', 'common': '共同适配起点', 'uniform8': '统一 LoRA rank-8',
              'uniform16': '统一 LoRA rank-16', 'E0': '固定常规专家 E0', 'E1': '固定雨湿专家 E1',
              'known': '环境标签选专家（诊断）', 'predicted': '输入预测场景选专家', 'swapped': '交换环境标签（诊断）'}
    methods = list(labels)
    text = '''**整图场景专家实验结论｜2026-12-06**

本轮已经完成八卡正式训练、完整原生验证/测试、公共四条件统一七指标及实际路由执行核验。结论是：当前按“日间常规／日间雨湿”训练并按整图选择专家，产生了可以测量的差异，但尚未证明它比同预算统一 LoRA 具有稳定的综合优势。公共测试存在指标权衡，专家相对优劣也随重建质量改变。这个结论只针对本轮两专家、四层 LoRA、固定预算和现有数据，不能外推为所有多专家路线无效。

**实验究竟改了什么**

冻结官方 DiffusionHarmonizer，在 DiT block 4、9、14、19 的 FFN 输出线性层加入 LoRA。每个专家是一套覆盖全部四个适配层的 rank-8 参数；一幅输入图只选择一个专家，所有空间位置和层都使用该专家。路由由冻结 DA-CLIP 的整图特征加逻辑回归分类器完成，不用 GT 或资产掩码。保持 τ=250、无历史、一次 DiT/去噪调用，不加入频率、正交、时序或新损失模块。

比较语义表示、退化表示及拼接表示后，训练 log 分组交叉验证选正则，验证集选表示；最终固定拼接表示、C=0.01。验证的类别/log 均衡分类分数分别为 0.88979、0.89948、0.93325。模型实际推理采用在线 batch=1 的分类决定，未用测试修复分数改分类器。

common 从官方权重训练两遍数据。统一 rank-8、统一 rank-16、两专家银行分别从 common 出发再训练两遍，三分支共用样本顺序和权重，各 2,994 次更新、23,940 次样本呈现；银行合计领取这一预算。rank-8 为 204,800 个 LoRA 参数，rank-16 与双专家均为 409,600 个。分类器另有冻结 DA-CLIP 编码器及 1,025 个逻辑回归系数/偏置，容量对照只匹配 LoRA，不宣称总模型或总计算量完全相同。

训练分辨率 1024×576；BF16 主干、FP32 LoRA；AdamW 学习率 2e-5、betas=(0.9,0.999)、weight decay=0.01、clip=1；损失为 MSE + 0.3×clamp(LPIPS-VGG,0,0.3)。专家训练按环境标签选一套参数计算数据梯度，共享全局优化器时钟。

**数据和评测成员**

使用现有 new/production_f9c0698a8bcf40db 与 next50/production_105302f8eeb46efd 两批清洗 pair，input 对同曝光实拍 gt，重建 target 不参与监督。训练集两批分别为 9,712 / 2,258 对，验证集为 2,490 / 905 对，测试集为 2,145 / 605 对；夜间 277 对均来自 new。原图和目标未重制。将原训练中的一个雨湿采集 log 依固定 SHA 排序移入验证，不看修复得分；旧 U 见过它，因此本轮重新建立 common。

| 集合 | 常规 pair／log | 雨湿 pair／log | 合计 pair |
|---|---:|---:|---:|
| 训练 | 9,761／11 | 2,209／3 | 11,970 |
| 验证 | 2,810／5 | 585／1 | 3,395 |
| 测试 | 2,146／3 | 604／1 | 2,750 |

夜间 277 对只有一个采集 log，单列域外描述，不纳入正式训练/验证/测试。公共测试的三个 log 与本轮训练、验证完全隔离。完整原生测试含六场景、四个 log；公共七指标是其中三个场景的固定 CAM_FRONT 连续片段，不能视为另一批完全独立场景证据。

公共评测采用真实 512×288 推理 PNG，而非缩小 1024 输出。每条件 683 帧、36 个十六帧片段，multi 使用 2,053 个资产×帧裁剪和 1,533 个投影参考；30k/5k×multi/none 四条件均完成。直接复用统一七指标数值核心、特征权重、GT、裁剪、视频片段、精度和聚合。官方 A0 四条件全部适用指标的复算差值均为 0。

**公共主表：30k＋多对象回插**

下表最优仅在可部署行中标粗；known/swapped 是归因诊断。公共历史微调 A0 的训练来源不同，完整四条件报告另列它和所有方法的差值，不能用跨训练来源差值归因于场景路由。

'''
    main_scores = shared['long_multi/test/30k']
    eligible = [m for m in methods if m not in ('known', 'swapped')]
    best = {k: (max if k in ('DINO', 'Temporal') else min)(main_scores[m][k] for m in eligible) for k in metrics}
    text += '| Method | FID ↓ | FVD ↓ | FID-A* ↓ | LPIPS ↓ | DINO ↑ | Temporal ↑ | Geometry ↓ |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for m in methods:
        cells = []
        for k, d in zip(metrics, digits):
            value = main_scores[m][k]; cell = f'{value:.{d}f}'
            if m in eligible and value == best[k]: cell = '**' + cell + '**'
            cells.append(cell)
        text += '| ' + labels[m] + ' | ' + ' | '.join(cells) + ' |\n'
    text += '\n**实际路由相对统一 rank-8 的变化**\n\n差值均为方法减基线，使用完整精度后才显示舍入。\n\n'
    text += '| 条件 | FID ↓ | FVD ↓ | FID-A* ↓ | LPIPS ↓ | DINO ↑ | Temporal ↑ | Geometry ↓ |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for group in ['long_multi/test/30k', 'long_multi/test/5k', 'long_none/test/30k', 'long_none/test/5k']:
        scores = shared[group]
        cells = ['N/A' if scores['predicted'][k] is None else f"{scores['predicted'][k] - scores['uniform8'][k]:+.{d}f}" for k, d in zip(metrics, digits)]
        text += '| ' + group + ' | ' + ' | '.join(cells) + ' |\n'
    text += '''
主条件的 FID 有小幅改善，资产 FID-A* 和 LPIPS 没有改善，FVD 与 Geometry 也退化。DINO 提高表示更接近同帧 Input 的内容特征，不等价于更接近实拍 GT。5k 条件下路由改善 FID/FVD/LPIPS，但 multi 的资产 FID-A* 与 Geometry 仍退化；固定雨湿专家在 5k 的整体 FID/FVD/LPIPS 还优于动态路由，因此这些收益不能直接归给“选对环境专家”。

common 已取得主条件 FID-A* 41.63、FVD 712.73；继续适配的三分支没有在所有指标上同步改善。相对官方模型的大部分恢复收益应首先归入数据适配，不能全部算作专家分工收益。

**完整原生测试：专家是否形成稳定专长**

下面仅复用本路线原有 LPIPS 做机制诊断，分辨率为 1024×576、评分在 PNG 量化前；重复曝光先合并，再按场景等权。不能把它与公共 512 主表的 LPIPS 数值混填。原生的历史资产 LPIPS 保留在原始记录，不加入统一七指标主表。

| 方法 | 常规场景 LPIPS ↓ | 雨湿场景 LPIPS ↓ | 六场景等权 LPIPS ↓ |
|---|---:|---:|---:|
'''
    for m in methods:
        s = native['scores'][m]
        text += f"| {labels[m]} | {s['environments']['day_ordinary']:.5f} | {s['environments']['day_rain_wet']:.5f} | {s['scene_equal']:.5f} |\n"
    text += '\n常规测试场景上 E0 优于 E1，也略优于统一 rank-8；但雨湿测试上 E1 的 LPIPS 为 0.36175，差于 E0 的 0.35925、统一 rank-8 的 0.35802 和 rank-16 的 0.35539。验证雨湿 log 曾出现 E1 略优于 E0，这一关系未在独立测试雨湿 log 上重复。因此，不能声称已经获得泛化有效的雨湿专长。实际路由在六个测试场景中的四个略有改善、两个退化，整体 LPIPS 高于统一 rank-8；rank-16 在六个场景均优于 rank-8。\n\n完整测试相对统一 rank-8 的场景等权差值及 log 聚类 bootstrap 95% 区间：\n\n'
    for m in ['uniform16', 'known', 'predicted', 'swapped']:
        s = native['uncertainty'][m]; lo, hi = s['log_cluster_bootstrap_percentile_95']
        text += f"- {labels[m]}：{s['scene_equal_delta']:+.6f}，区间 [{lo:+.6f}, {hi:+.6f}]。\n"
    text += '''
该区间保留场景等权主估计量，以独立采集 log 为重采样单位；只有四个测试 log、一个雨湿 log，且训练只有一个随机种子，不能解释为已验证训练稳定性或天气泛化。

公共 512 测试揭示了更具体的问题：30k 时 E0 在三个场景的 LPIPS 均低于 E1，包括雨湿场景；5k 时 E1 在三个场景均低于 E0，包括常规场景。专家偏好随重建质量反转，尚未表现为可靠的“常规选 E0、雨湿选 E1”规律。不能只看参数发生变化或按标签选择就宣称学到了环境专长。

**分类错误和视觉核对**

公共 multi 的环境误分类从 30k 的 11/683 增至 5k 的 119/683；同曝光 5k/30k 的路由有 108/683 不一致。分类器会受输入重建质量影响，但错误环境标签偶尔也会选到修复更好的专家，因此 known 是“按环境标签选择”的诊断，不能当成每图修复质量的绝对上限。每帧独立分类也存在相邻帧切换，本轮未新增时序模块或路由平滑。

已查看三个预先固定的中间帧，以及三个公共场景的主条件改善/退化极值和雨湿 5k 的改善/退化极值。另从预先固定保存的 72 张原生测试视觉子集中查看改善、退化各一例，未把它们称为全部 2,750 对中的极值。各方法普遍缓解部分重建伪影，但车身细节、建筑文字、湿路面灯光反射仍与 GT 有明显差距；有些正确分到雨湿专家的帧仍比统一 LoRA 差。样例选择、原始路径、像素哈希和逐例观察全部保留；这是诊断核查，未冒称独立人类偏好测试。

**实际跑过、源码核验及未验证内容**

实际完成：四个正式八卡训练阶段；语义/退化/拼接分类比较；全部原生验证和测试；所有专家跨环境处理；四条件统一七指标；12 次真实整图路由前向与所选专家保存输出逐像素一致；单次去噪、冻结主干、数据和权重身份核验。

双专家复制 common 的输出在固定检查样例逐像素一致。rank-16 的 FP32 更新矩阵与 common 相同，但 BF16 矩阵计算形状改变导致固定样例存在像素差，正式初始化四张图最大分别为 19、3、4、5 个灰度级，平均 0.137–0.196；不把它描述为所有分支初始输出完全相同。主要分工归因使用 bank 与 uniform8。

UniRestorer 已取得官方源码归档并记录 SHA；作者两个公开权重入口返回登录 HTML，补查公开模型源未找到已核实的可用文件。因此没有严格加载或官方整模型推理结果，不报告它的效果。DA-CLIP 作者权重已在本实验严格加载并实际使用。没有另训完整超分模型，也没有把外部超分接在 Harmonizer 前面。

数据还有既有限制：环境标签来自元数据与先前视觉核查，不是独立人工环境标注；旧实验曾查看过原测试集；官方预训练成员未知。上述限制与单一雨湿测试 log、缺少独立夜间数据一起限定结论。

**交付与后续判断**

保留本轮所有结果和统一 LoRA 对照。当前证据支持继续研究整图条件与修复策略的关系，但不支持仅凭本轮结果宣布天气专家方案有效，也不支持马上以该路由替换统一适配。两专家是这次有监督环境划分的实验规模；若另立四专家实验，需区分专家数量、容量、路由和训练数据的影响，不能把它混入本轮已经冻结的结果。

文件入口（相对本报告目录）：

- [最终实验归档入口](../README.md)、[白底视频对比](videos_white/index.html)。

- [四条件统一七指标完整表](../seven/evaluation/evaluation_report.md)、[完整精度 CSV](../seven/evaluation/all_conditions_full_precision.csv)、[两种基线差值](../seven/evaluation/metric_deltas.json)。
- [原生测试专家矩阵与区间](test_specialization.json)、[验证专家矩阵与区间](val_specialization.json)、[公共逐场景分数](shared_scene_scores.json)。
- [固定视觉核查](fixed_visual_review.json)、[改善与退化核查](diagnostic_visual_review.json)、[原生视觉核查](native_visual_review.json)、[路由诊断](shared_routing_diagnostics.json)。
- [训练/全量计算核验](../audit/computation_complete.json)、[初始化数值核验](../audit/formal_initialization.json)、[源码身份复核](../audit/source_recheck.json)。
- [协议](../protocol.json)、[训练/验证/测试清单](../data)、[权重](../training)、[日志](../logs)。
- [本机运行与复现指南](../../../场景专家运行指南.md)。
'''
    (root / 'reports/实验结论.md').write_text(text)
    print('SCIENTIFIC_REPORT_WRITTEN', flush=True)


if __name__ == '__main__':
    main()
