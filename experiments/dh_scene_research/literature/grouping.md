**已有分类标准与场景专家的可移植依据**

核验日期：2026-12-03 UTC。本文补充超分、和谐化调研，重点核对“按什么分组、怎样得到专长”。论文/源码是设计依据，本轮没有运行这些整模型，不能写成 Harmonizer 已有收益。

| 分类标准 | 代表依据 | 能回答什么 | 本项目处理 |
|---|---|---|---|
| 已知环境或任务类别 | WGWS-Net、LoRA-IR | 按已知域专门训练是否有益 | 天气/光照先作为多标签描述；当前夜景仅一个log，不能独立证明夜间专家泛化 |
| 物理退化过程及强度 | MoESR、MoE-DiffIR | 不同模糊核、压缩档是否需要不同恢复器 | 渲染来源可以记录；不能把重建5k/production名称直接当最佳专家标签 |
| 参考恢复器的恢复难度 | ClassSR | 简单/困难输入是否需要不同容量 | 训练侧GT可用于难度监督；不能由测试GT分组或选专家。原文是图块和计算分配，须改变粒度 |
| 退化表示的层次聚类 | UniRestorer | 相似修复条件可否形成专家训练域，分类越细是否更好 | 优先研究候选；只在训练log拟合特征处理和聚类，按完整输入图像而非token路由 |
| 语义内容、城市、相机 | SeD仅提供语义条件监督的参考 | 内容会影响纹理需求，但也会混淆退化 | 作为混杂检查，不能仅按道路/车辆语义聚类就宣布修复域成立 |

**ABAIR 支持先专门训练低秩适配器，再按输入组合的组织方式。**

[论文 v2](https://arxiv.org/html/2411.18412v2)将流程分为共同恢复器预训练、每种退化单独训练LoRA、训练图像级条件估计器。主干在适配阶段冻结，适配器在估计器阶段冻结；one-hot与soft-weight分别选择或加权完整低秩增量。本文仅据此借鉴训练组织，不使用其合成退化或去暗、去雨目标。[2026期刊版本](https://www.sciencedirect.com/science/article/pii/S1077314226001621)延续该框架。

重新检查[作者仓库](https://github.com/davidserra9/abair)：当前根目录只有.gitignore、LICENSE、README，README仍写代码和权重尚待发布。因此其机制已经论文核对，官方训练实现和权重没有取得。不能把它列为已跑通的复现项目。证据：`../evidence/abair_tree.json`、`abair_readme.md`。

**UniRestorer 为“不按天气硬切类”提供了直接的方法依据。**

[论文](https://arxiv.org/abs/2412.20157)在训练数据的退化表征上做层次聚类，为各组训练专家，并联合估计退化与合适粒度。粗类别可缓解精细类别估计错误；更细不保证更好。会议身份以[ICLR 2026正式页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04fb0ea2010694af12735724a601a3b4-Abstract-Conference.html)为准，不能称CVPR 2025。论文版本中的簇数并非我们数据的建议专家数。

当前官方[推理入口](https://github.com/mrluin/UniRestorer/blob/main/inference.py)设置 `num_experts=[1,7,17], topk=1`。`UniRestorer.forward`从输入的DA-CLIP退化分支获得整图向量，计算叶节点和粒度路由，由dispatcher仅执行选中样本对应的专家。专家总共25个，包含Restormer、DehazeFormer、RetinexFormer、NAFNet等不同网络，部分为LoRA变体；不能描述成25个轻量LoRA，或认为一次输入必须执行25次恢复。

已读[网络](https://github.com/mrluin/UniRestorer/blob/main/basicsr/models/archs/unirestorer_arch.py)、[专家构建](https://github.com/mrluin/UniRestorer/blob/main/basicsr/models/archs/init_experts.py)及TRAIN.md。条件来自输入；完整专家冻结于路由阶段。训练说明仍为TODO，推理权重有链接，但本轮未下载和加载。它能支持“分组、专训、再学习路由”的设计，不提供我们可以直接照抄的完整单步Harmonizer训练配方。

本项目推导：采用训练集输入条件表征得到少量组，再训练同容量LoRA，可隔离“按组学习”这个变量；不复制25个不同完整网络。必须验证表征是否只编码城市/相机/道路内容，以及专家之间是否出现跨log的能力互补。聚类图漂亮不构成有效性证据。

**UniRestorer++ 是相关的新进展，但本轮不作为已验证可运行依赖。**

[2026-11预印本](https://arxiv.org/abs/2611.06042)进一步研究逐步细分退化组与组专属专家，也包含区域路由；我们只参考分组与专家规模的关系，不引入区域路由重新改变研究对象。

[当前README](https://github.com/mrluin/UniRestorer_plusplus/blob/main/README.md)将恢复训练等阶段标为尚未连接；但实际读取 `tools/train_cluster_lora.py` 与 `basicsr/restoration_training/pipeline.py` 后，已经存在读取成员清单、只启用指定LoRA、调用训练、保存权重的实现。`routing_stages.py`也有DER与joint阶段实现。因此应记录“README与源码状态不一致”，而不能只凭README宣布代码不存在。

当前训练入口的主要配方仍要求显式填写，所读pipeline构造CPU模型，尚未核实CUDA、完整数据产物及权重的端到端运行。保存了工具入口和底层实现的内容哈希，本轮不安装、不训练，也不声称复现论文结果。对我们的价值是提醒类别应随证据细分；不是让当前25个log立即承担深树专家训练。

**推荐的分类原则是：输入可判断、训练组可迁移、专属能力可验证。**

主候选为训练侧输入退化/成像条件表征的粗粒度分组；天气和光照保留为独立解释标签，避免把夜雨强行塞进单一互斥天气名。具体特征与K在独立log开发验证上确定，不能把测试误差、测试GT最优专家或最优时间步反推为正式类别。完整执行顺序见[下一轮协议](../下一轮协议.md)。
