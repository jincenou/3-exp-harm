# 现有实验的数据证据、归因边界与 EDGAR / SPVC 核验

核验时间：2026-12-01。范围：只读源码、配置、既有审计和发布元数据；文献核对作者原文与仓库。没有改动训练、启动新实验、重新解码全量图像或操作 GPU。本文的后续诊断建议不改变正在进行的 B0–B3 主实验。

## 1. 当前实验真正回答什么

当前主张应限定为：在固定新版 pair、已训练 Harmonizer 权重、冻结主干、单帧单步条件下，独立空间门控是否比固定混合、共享强度门控带来可重复的质量收益。不能把 B3 相对未经微调 B0 的全部收益归于多专家。

源码事实：[config.json](/mnt/ojc/workplace2/dh_moe/config.json)、[experts.py](/mnt/ojc/workplace2/dh_moe/code/experts.py:18)、[train.py](/mnt/ojc/workplace2/dh_moe/code/train.py:72)。4 个 DiT FFN 输出投影位置为 4/9/14/19，维度 5120→1280，每个位置两个 rank-4 低秩增量，alpha/rank=1。所有新增 B 矩阵为零，门控头为零初始化；插入时按层固定随机种子，不因 B1 没有 router 改变后续层初始化。

| 对照 | 实际计算 | 能回答的主要问题 |
|---|---|---|
| B0 | 冻结原版 Harmonizer | 当前模型在新版数据上的原始质量 |
| B1 | base + 0.5E1 + 0.5E2 | 同预算低秩适配相对零微调的收益 |
| B2 | base + g(E1+E2)，g 是两路 sigmoid 的均值 | 对两路共同调节修复强度的收益 |
| B3 | base + g1E1 + g2E2 | 相同参数预算下允许相对权重随位置变化的收益 |

B2 与 B3 使用相同两输出 router、专家初始化和训练预算，是当前最强的归因对照。B1→B2 同时增加了门控参数与非线性，不能称为仅改变空间性。B3 的独立 sigmoid 没有归一化成和为 1 的概率，也没有稀疏 top-k；两路专家始终都计算。[实际 forward](/mnt/ojc/workplace2/dh_moe/code/experts.py:33)

**代数推论，非新实验结果：** B1 的两路线性 rank-4 增量可合并为 rank≤8 的单 LoRA；B2 是同一 rank≤8 增量乘标量门控；B3 可写成 rank-8 潜空间分为两个 rank-4 组、各自受输入条件调制。因此当前四组能检验“相对门控自由度是否有用”，不能仅凭名称证明专家具备语义分工，或排除更一般的条件 LoRA 解释。若以后加入普通 rank-8 对照，必须匹配组合方式、初始化尺度与优化器参数化；仅设置相同 rank 数不保证训练等价。

现配置为 1024×576、BF16、时间点 250、历史帧 0、每次预测一次 DiT 调用。B1–B3 各 1500 更新、有效 batch=8、相同样本顺序和损失；用户已允许在 GPU 1/3/6 分别训练，通过累积保持预算。[读取与缩放](/mnt/ojc/workplace2/dh_moe/code/data.py:14)、[每次一步断言](/mnt/ojc/workplace2/dh_moe/code/evaluate.py:55)

## 2. 数据数量、划分与监督

固定新版发布：`production_fd16d868f91f8388`。全发布 16,248 pair、34 场景；其中本轮新增 15,472 pair，历史 139 组没有混入当前 pilot。pilot 按实例排除 8 个朝向问题与 1 个车体类别问题，保留 13,951 pair、33 场景、23 个 nuScenes log。原发布没有改写。[数据说明](/mnt/ojc/workplace2/dataset/new/README.md:5)、[排除和日志隔离代码](/mnt/ojc/workplace2/dh_moe/code/freeze.py:19)、[审计](/mnt/ojc/workplace2/dh_moe/audit/inventory.json)

| 集合 | pair | 场景 / log | edited | unedited |
|---|---:|---:|---:|---:|
| train | 10,611 | 25 / 16 | 4,054 | 6,557 |
| val | 1,705 | 4 / 3 | 698 | 1,007 |
| test | 1,635 | 4 / 4 | 755 | 880 |

现有审计的跨集合 scene、log、GT hash 重叠均为 0。数千帧不能替代独立场景数：本轮测试只有 4 个独立场景，适合逐场景报告探索性一致性，不能凭帧级 bootstrap 宣称广泛显著性。正式比较沿用完整共同测试集，不能把旧 pair 得分混入模型增益。

图像是同相机同曝光 1600×900；`input=C` 为移除原对象并回插生成资产的图像；`gt=G` 为原始 nuScenes 实拍；`target=R` 是同曝光未编辑 SplatAD 重建；`mask` 是插入资产可见 alpha。当前训练明确读取 `input→gt`，没有把 `target` 当 GT。[数据角色](/mnt/ojc/workplace2/dataset/new/README.md:26)、[读取代码](/mnt/ojc/workplace2/dh_moe/code/data.py:21)、[原始像素追踪记录](/mnt/ojc/workplace2/dh_moe/audit/trace.json)

上述 `trace.json` 样例含已排除的 `d2a265d6…` 实例，是语义筛选前的来源追踪证据，只说明生成/监督管线，不构成当前保留集的视觉有效性证据。本次另从保留清单核对 `scene-0002 / CAM_FRONT_LEFT / exposure_id=3d655c26d5fb906cf666b7f974d62991`，其 group/audit 路径记录于 [triplet_metadata.json](/mnt/ojc/workplace2/dh_moe/research/triplet_metadata.json)；这是元数据连接核对，未新增图像质量认证。

本次只连接已有 JSONL 元数据，额外确认全部 8,444 个 unedited pair 的 input/target SHA256 一致；未重新读取图像字节。统计见 [metadata_counts.json](/mnt/ojc/workplace2/dh_moe/research/metadata_counts.json)。所以可以可靠区分“未发生可见插入的重建来源输入”与“执行插入构造的输入”，但这不是视觉退化类型分类。

### edited 和现有元数据不能提供四类退化真值

`reconstruction_defect_labels`、`combined_defect_labels` 在审计里都明确为 `unknown`。[字段](/mnt/ojc/workplace2/dh_moe/audit/inventory.json:348)

edited 不表示背景干净、只存在资产不协调；unedited 不表示重建一定损坏、也不表示轻退化。alpha 只编码可见贡献和构造位置。白天/夜间、对象数、alpha 面积、训练渲染来源也不能直接替代视觉严重度标签。因此不能直接将它们包装成“重建伪影 / 外观不协调 / 复合 / 轻退化”监督，或声称已经具备 ABAIR 式按已知退化类别预训练的两个干净任务集。

已有 197 个实例的最大可见视角及 42 张额外场景预览是有限抽查；排除了已发现的问题，但外观、尺度、接地高度与资产身份差异仍可能存在。[抽查边界](/mnt/ojc/workplace2/dh_moe/code/freeze.py:45) 来源审计还标记 `candidate_pending_visual_quality`、`training_quality_certified:false`。来源追踪通过不等于每图语义对齐认证。

若以后需要退化条件实验，先在 train/val 的固定诊断子集分别标注“背景有无可见问题”“插入区域有无外观问题”和问题位置；四类由两个独立轴组合，保留未知项。无需先扩大数据，也不要给专家预定语义。可用来源类别做来源条件研究，但必须按来源条件命名。

## 3. 三元组适合构造操作反事实，不能当纯退化因果对照

**可做：** 固定同一曝光、同一模型、同一精度和推理随机状态，分别输入 R 与 C，对共同 G 计算同一区域损失。定义插入操作额外负担：

`D_m(Ω) = L_Ω(f_m(C), G) − L_Ω(f_m(R), G)`。

对 LPIPS/像素误差等越小越好的损失，进一步比较 `D_B3−D_B1` 或 `D_B3−D_B2`，可检验独立门控是否减少这套“原对象移除+生成资产回插”操作造成的额外负担。PSNR/SSIM方向需单独说明，不能直接混合成同一符号。该诊断无需改当前 input→gt 训练。

**来源支持：** 发布定义明确 R/C/G 同曝光；生产渲染先保存未编辑 target，移除 actors 后重渲染背景，再叠加可见资产并复原场景检查 target；GT 来自该曝光原图。[渲染 target / 移除](/mnt/ojc/workplace2/splatad_pair/tools/render_object_subsets_v9.py:327)、[合成 / 复原 / GT](/mnt/ojc/workplace2/splatad_pair/tools/render_object_subsets_v9.py:445)、[曝光与 GT 校核](/mnt/ojc/workplace2/splatad_pair/tools/audit_subset_locality.py:149)。这些是现有生产源码逻辑；本次未对发布记录的聚合 code hash 重新重建构建链，不能将当前脚本字节声称为所有历史产物的精确生产提交。

**区域要覆盖移除操作：** native 删除改变了重建背景，限制在投影盒的 edit envelope 内；该 envelope 带物理扩展、像素 halo 和 feather，通常大于插入可见 alpha。即使可见 alpha 为 0 的像素，也可能受到 native 删除影响。[envelope 定义](/mnt/ojc/workplace2/splatad_pair/editing_envelope.py:8)、[局部混合](/mnt/ojc/workplace2/splatad_pair/local_edit_composition.py:4)。应至少分开资产可见区、编辑 envelope 内资产区之外、编辑支持外区域；像素级实际支持需在诊断样例核查 C−R，并处理 alpha 量化/软边界。不能把 `1−visible_alpha` 直接称为未编辑背景。

全部 13,951 条当前 pair 的 groups 元数据都有 `native_actor_alpha`、`unoccluded_asset_alpha`、`edit_envelope` 和逐实例 alpha 引用，见 [triplet_metadata.json](/mnt/ojc/workplace2/dh_moe/research/triplet_metadata.json)。这只是元数据覆盖，未重新验证这些辅助 PNG 的解码和逐像素正确性。示例保留 group 为 `b385fda51a7151430a1a269f0f34a3bf3a50edb488a116cf39ef7c500d455801`，其生产审计明确 RGB-over-native-CNN 合成为近似。

**解释边界：** R 保留原重建里的原对象；C 是生成资产，绑定同 instance token 只能证明来源关系，不能证明车体、纹理、身份细节精确一致。C−R 同时含删除、遮挡、几何和外观差异，因此上述诊断是构造操作反事实，不能解释为纯外观不协调、纯背景损伤的独立因果贡献。input→target 也不是干净的资产修复监督，因为 target 本身仍有重建误差。

## 4. 连续片段确实存在，但本轮主结果仍为单帧

原发布 1,081 个六相机窗口长度 1–10；各相机是自身真实曝光时间，非严格同步、非固定 FPS、无插帧。排除问题实例后保留 1,006 个窗口。此次连接保留 pair、group、window，检查完整六路与各自时间严格递增，结果没有缺失相机序列。[窗口合同](/mnt/ojc/workplace2/dataset/new/README.md:64)、[metadata_counts.json](/mnt/ojc/workplace2/dh_moe/research/metadata_counts.json)

| 集合 | 多帧窗口 | 至少 5 帧的六相机窗口 | 同相机 ≥5 帧片段 | 第五帧及以后有效 pair | 覆盖场景 |
|---|---:|---:|---:|---:|---:|
| train | 521 | 77 | 462 | 924 | 22 |
| val | 82 | 17 | 102 | 168 | 3 |
| test | 78 | 8 | 48 | 78 | 4 |

test 的 48 个相机片段来自 8 个六相机窗口、4 场景，不能按 48 个独立场景计。已有数据可以支持超过四帧的官方时序分支工程核验，但现 B0–B3 历史数为 0，尚无时序质量结论。以后启用历史时必须每组用自己的过去输出，不能共享基线历史；不混跨相机帧、不把真实时间间隔假设成恒定。以目前短片段与独立场景数，FVD 至多为谨慎的补充统计，不能替代逐片段时序检查。

## 5. 当前评价的覆盖与缺口

已有全图 LPIPS/PSNR/SSIM、共同 alpha 联合框裁剪指标、按场景等权结果、edited/unedited 分层、输入本身得分、改善/退化可视化；单步调用数有运行断言。[evaluate.py](/mnt/ojc/workplace2/dh_moe/code/evaluate.py:16)

需保持的解释限制：

- `asset_*` 是多个可见资产联合 bbox 加 padding 的裁剪分数，含背景，可能跨多个对象；不是逐实例或精确 mask 的资产指标。[ROI](/mnt/ojc/workplace2/dh_moe/code/evaluate.py:64)
- 门控图每 100 张抽样；当前 gate 差值与专家 RMS 是全局统计。空间变化和两路激活不等于语义分工，尤其 gate 数值受专家增量尺度影响。[采样](/mnt/ojc/workplace2/dh_moe/code/evaluate.py:78)
- B3 验证集均值门控干预可检查其输出是否依赖相对门控；它是训练后干预，不能替代重新训练的 B2。尚无“保持专家不变、打乱空间路由”、单专家关断或区域专家贡献检查。[限制与开关](/mnt/ojc/workplace2/dh_moe/code/evaluate.py:26)
- 实拍 GT 中的原对象与生成资产可能不完全一致；PSNR 下降不必然是和谐化更差，感知指标改善也可能伴随身份改变。需按同位置看身份、结构、接地和保真性，不仅看平均清晰度。
- 训练 LPIPS 先截断到 0–0.3，超阈值样本该项梯度为零；评估 LPIPS 不截断。各组相同，所以不是组间配方混杂，但难样本的感知学习能力应结合训练分布解释，勿中途改损失。[train.py](/mnt/ojc/workplace2/dh_moe/code/train.py:79)
- 延迟包括 VAE 编解码和一次 DiT，排除读盘、指标、门控统计；共享服务器其他负载未控制。峰值显存含驻留 LPIPS 与 GT，不能作为纯模型显存。[记录口径](/mnt/ojc/workplace2/dh_moe/code/evaluate.py:102)
- 当前一个训练随机种子，测试 4 场景。正结果需要看每场景、ROI 与全图是否一致；负结果只能否定这组插入位置、秩和预算的设计，不能否定所有多专家方法。

建议先完成既定四组及完整留出集，再选择诊断。最有价值的是 B3−B2 的逐场景增益、构造操作反事实、保持总强度的路由干预及区域实际专家贡献；不是立刻把三个新路由机制一起加入网络。

## 6. EDGAR：论文身份与作者实现

正确论文是 **Efficient Diffusion-Driven Gaussian Avatar Refinement via Synthetic Failure**，arXiv **2611.07909**，2026-11-05；作者 Kwan Yun、Minhyeok Bang、Colette Suhjung Koo、Junyong Noh。[原文](https://arxiv.org/abs/2611.07909)

作者仓库 [kwanyun/edgar-code](https://github.com/kwanyun/edgar-code)，本次读取提交 `7954c5b9a144828d266e39c2d576b7f4ca2a2547`。原文是头像重建修复：单步 SD-Turbo/Difix3D+ 系统加参考身份特征与六专家，修复结果再作 3D 头像优化伪目标。论文 MoE 消融收益并非各指标一致：表 5 的单视图 LPIPS，无 MoE 与六专家均为 0.0580；表 6 单视图 CSIM 无 MoE 略高，但多视图六专家更好。它提供单步修复 MoE 先例，不是驾驶场景空间分工已成立的证据。[论文方法与消融](https://arxiv.org/html/2611.07909v1)

官方源码的关键差别：

- `GlobalRouter` 先对 tokens 求均值，再 MLP 与 softmax；输出每个样本的六路权重，是**图像级路由**。[model.py](https://github.com/kwanyun/edgar-code/blob/7954c5b9a144828d266e39c2d576b7f4ca2a2547/src/edgar/model.py#L64)
- 专家是 `copy.deepcopy(block.ff)` 的完整 FFN 复制，共六份，不是六个 LoRA 增量。[加入专家](https://github.com/kwanyun/edgar-code/blob/7954c5b9a144828d266e39c2d576b7f4ca2a2547/src/edgar/model.py#L227)
- `moe_forward` 对每个样本 argmax 选择一个专家，所选输出不乘路由概率；路由的可微训练信号来自负载均衡辅助项。这与本项目按空间位置、两路 dense sigmoid 调制显著不同。[unet.py](https://github.com/kwanyun/edgar-code/blob/7954c5b9a144828d266e39c2d576b7f4ca2a2547/src/edgar/unet.py#L147)
- 训练还涉及参考投影、VAE 适配等，不能将其总收益当作冻结 Harmonizer 只加专家的等预算证据。[训练开关](https://github.com/kwanyun/edgar-code/blob/7954c5b9a144828d266e39c2d576b7f4ca2a2547/src/edgar/model.py#L238)

公开资产已核实：仓库含训练/推理与头像对接代码；[官方 checkpoint release](https://github.com/kwanyun/edgar-checkpoint/releases/tag/v1.0) 有 `edgar_exp6.zip`（1,801,316,102 bytes）及 SHA256 文件；[CAFCA 数据 release](https://github.com/kwanyun/edgar-set-cafca/releases/tag/v1.0) 公开。README 说明完整 Both 数据受权限限制，公开资产不等于全量训练数据与所有消融实验都公开。[README](https://github.com/kwanyun/edgar-code/blob/7954c5b9a144828d266e39c2d576b7f4ca2a2547/README.md)

状态：原文、实现与 release 元信息已核实；本轮没有下载权重或运行 EDGAR。它不是当前四组实验的必要复现依赖。

## 7. SPVC：另一个 arXiv 身份，不是 EDGAR

正确论文是 **Structured and Panoptic Video Fixing for Cross-Dataset Driving Scene Rendering**，arXiv **2608.17420**，2026-08-18。[原文](https://arxiv.org/abs/2608.17420)、[作者项目页](https://li00147.github.io/SPVC-Project-Page/)。不能使用 EDGAR 的 2611.07909 链接引用此工作。论文 v1 与当前项目页的作者列表存在版本差别，引用应绑定具体版本，不混写题录。

它针对驾驶重建与资产插入的联合修复，数据构造包括弱重建、跨视角和车辆资产替换，因此与本项目的数据问题相关；其方法依赖视频扩散、结构控制、参考视频等，不是当前单帧双专家对照。论文默认 25 帧、50 去噪步，故其效果不能直接支持单步质量/耗时主张。[原文数据及实验](https://arxiv.org/html/2608.17420v1)

作者仓库 [Li00147/SPVC](https://github.com/Li00147/SPVC)，核验提交 `e2d78a3b9ff8f1aa070f048a8d2589e4c2a25a7e`。源码默认 Wan2.2 控制模型、25 帧、50 步；载入高/低噪声分支的两个 LoRA，不是同图位置专家。README / 源码配置默认 800×464，论文实验文字为 800×448，复现实验时需要明确版本。[inference.py](https://github.com/Li00147/SPVC/blob/e2d78a3b9ff8f1aa070f048a8d2589e4c2a25a7e/scripts/inference.py#L90)

公开仓库含推理、两阶段训练入口、预处理和评估代码；README 链接 [SPVC checkpoint 文件夹](https://drive.google.com/drive/folders/1aYXswvRi06QhRtfB2YZeIo9nYB8qZsRV) 与 [小规模训练样例文件夹](https://drive.google.com/drive/folders/120HI_5RPTixDyt7Air3FhnW8X4odrQjW)，本次页面可访问。小样例不等于全训练集；预处理仍依赖驾驶数据和场景重建资产。[README](https://github.com/Li00147/SPVC/blob/e2d78a3b9ff8f1aa070f048a8d2589e4c2a25a7e/README.md)

状态：原文、默认推理配置与公开链接已核实；没有下载核验 Drive 二进制、安装环境或运行整模型。当前可借鉴数据问题与诊断维度，无需为这轮路由归因额外复现整套视频方法。
