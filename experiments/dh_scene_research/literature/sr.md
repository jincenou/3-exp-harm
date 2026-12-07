**场景条件专家：超分与通用图像恢复的论文、代码核验**

核验日期：2026-12-03 UTC。本文服务于“按整图场景条件训练、选择低秩专家，是否优于统一适配”的新问题。只进行论文与官方源码核验，没有安装模型环境、下载权重、运行这些网络或重训论文。官方源文件共 22 份保存在 `../evidence/sr/`，原始 URL、文件 SHA256 与检查范围见 [audit.json](../evidence/sr/audit.json)。分支 URL 可更新，本地内容哈希固定本次阅读版本。

**最值得借鉴的是 LoRA-IR 的条件路由与域适配组织方式，以及 MoESR 的先形成专业能力、再选择专家的验证逻辑。MoCE-IR 提供明确的整图路由例子，但其复杂专家、频率计算和损失不应在第一轮同时移入。** ClassSR 主要是图块难度分流；SeD 是语义条件判别器；MoE-DiffIR 是压缩任务的提示专家。不能因为这些论文含“语义”“分类”或“专家”，就视作同一种场景专家方法。

| 工作与一手来源 | 路由对象和专家分化来源 | 官方实现核验深度 | 对本任务的价值与边界 |
|---|---|---|---|
| [LoRA-IR，arXiv 2024](https://arxiv.org/abs/2410.15385)，[作者仓库](https://github.com/shallowdream204/LoRA-IR) | 图像级退化分类；先监督训练并冻结分类器，再由分类结果决定低秩专家激活 | 核验分类数据、训练入口、恢复网络、LoRA 算子和 Setting I 配置；默认 3 专家、rank=8、Top-1 | 最贴近“不同类型数据学不同适配器”；发现官方冻结设置被随后语句覆盖，不能直接把当前训练入口当作已验证 PEFT |
| [MoESR，WACV 2022](https://openaccess.thecvf.com/content/WACV2022/papers/Emad_MoESR_Blind_Super-Resolution_Using_Kernel-Aware_Mixture_of_Experts_WACV_2022_paper.pdf)，[作者仓库](https://github.com/memad73/MoESR) | 先按已知模糊核分别训练专家，再为整张输入选择核匹配专家 | 核验 `estimate_kernel`、配置与测试时微调入口；离线专家预训练过程仅经论文核实 | 证明“先专业化，再选择”是实质机制；其推理要先运行多专家并做测试时微调，不适合直接照搬单步流程 |
| [MoCE-IR，CVPR 2025](https://arxiv.org/abs/2411.18466)，[作者仓库](https://github.com/eduardzamfir/MoCE-IR) | 每个解码块按整图特征选择专家；专家容量、感受野不同，辅助损失鼓励低复杂度分配 | 核验 `RoutingFunction`、`AdapterLayer`、默认配置与训练损失；4 路复杂度专家、Top-1，加共享分支 | 可借鉴图像级路由和共性/差异分离；没有预分配晴天、夜间专家；官方推理门控含随机噪声 |
| [ClassSR，CVPR 2021](https://arxiv.org/abs/2103.04039)，[作者仓库](https://github.com/XPixelGroup/ClassSR) | 将图像切为小块，按恢复难度分到不同容量 SR 分支；预训练后联合优化 | 核验三分支 FSRCNN、分类器、训练模型与 README | 借鉴分支预训练和难度诊断；其单位是图块，目标主要是省计算，不能当作白天/夜间整图专家的直接证据 |
| [MoE-DiffIR，ECCV 2024](https://arxiv.org/abs/2407.10833)，[作者仓库](https://github.com/renyulin-f/MoE-DiffIR) | 面向不同编解码器/压缩程度，用退化先验选择提示组合 | 核验论文、README、测试命令及 `test.py`；未独立重算提示层 | 支持从输入估计退化条件；其专家是提示，不是本项目 FFN LoRA，默认推理为 200 步 |
| [SeD，CVPR 2024](https://arxiv.org/abs/2402.19387)，[作者仓库](https://github.com/lbc12345/SeD) | 预训练视觉语义用于判别器的条件化判断 | 核验论文与官方 README；没有声称检查全部训练路径 | 可说明语义条件影响纹理监督；不是专家训练/路由方案，引入会改变损失，本轮不应优先移植 |

**LoRA-IR 的官方代码说明了专家如何获得分工，也暴露了不能直接复用的地方。**

论文的 DG-Router 对低质图像同时使用全局视图和局部裁剪，融合成图像级退化向量，分类训练完成后冻结。恢复网络先预训练，再增加低秩专家，由该分类器的输出选 Top-k。这个顺序使专家接收的数据与已学习的条件分类关联，不必指望两个完全对称的专家仅靠最终重建损失自行分化。[论文方法](https://arxiv.org/html/2410.15385v2)

源码确认以下细节：

- [`classification/train_setting1.py`](https://github.com/shallowdream204/LoRA-IR/blob/main/classification/train_setting1.py) 的 `AllWeather_Dataset_cls_train` 从 snow、rain、raindrop 三类取样并返回标签 0/1/2。三类通过重复采样对齐长度。它使用退化类别监督，不是无监督自动发现天气。
- [`Setting1_Ft.yml`](https://github.com/shallowdream204/LoRA-IR/blob/main/Setting1/options/Setting1_Ft.yml) 实际是 `r=8, num_experts=3, top_k=1`，训练 100,000 步。论文 Setting I 称四任务，是因为 rain 数据同时涵盖去雨与去雾；不能据“4-task”写成四专家。
- [`PriorFtModel_arch.py`](https://github.com/shallowdream204/LoRA-IR/blob/main/basicsr/models/archs/PriorFtModel_arch.py) 将同一张图的 `probs` 传入多层 `Conv2dMix`。因此是图像级条件的低秩卷积适配，不是每个像素独立选择专家。
- [`ir_3input_model.py:209`](https://github.com/shallowdream204/LoRA-IR/blob/main/basicsr/models/ir_3input_model.py#L209) 先由冻结分类器得到 `probs,de_prior`，再送给恢复网络。训练恢复网络时使用的是分类器预测结果，不是直接读取 GT 退化标签。分类误差因而会影响专家的实际训练分布。
- [`loralib/layers.py:290`](https://github.com/shallowdream204/LoRA-IR/blob/main/loralib/layers.py#L290) 先 Top-k 掩码再 softmax；Top-1 时选中专家权重为 1。多样本训练分支仍计算全部专家并乘门值，不能将这种实现直接称为训练计算稀疏。单样本推理合并有效 LoRA 权重后做卷积。

有两个会影响本项目的源码问题：其一，[`IR3InputModel.init_training_settings:54`](https://github.com/shallowdream204/LoRA-IR/blob/main/basicsr/models/ir_3input_model.py#L54) 先调用仅训练 LoRA 的工具，紧接着又把 `net_g` 所有参数设为可训练。按当前入口，恢复主干会重新解冻；不能只看方法名或 `mark_only_lora_as_trainable` 就认为主干冻结。其二，`ConvMixLoRA.forward` 只覆盖 batch>1 或 batch=1 且 eval 的分支，batch=1 的训练没有返回路径。本项目的单卡 batch=1 不能直接复制此算子。

因此，适合移植的是“训练条件分类器→形成域专家→按输入选择”的机制；仍需在 Harmonizer 中单独实现参数白名单、单样本前反向、零增量等价性和冻结哈希检查。作者提供 Setting I 训练说明及 Hugging Face 权重链接，本轮未下载，其他论文设置不因论文有表格就视作代码已经公开。[官方使用说明](https://github.com/shallowdream204/LoRA-IR/blob/main/Setting1/README.md)

**MoESR 更接近用户提出的先分类再差异化训练，但其计算成本组织不适合本轮。**

论文按模糊核参数生成训练输入，分别训练核专属 SR 网络；推理利用输出锐度估计与核估计模块选择专家。这里每位专家的专业化来自明确不同的训练退化分布。[论文](https://openaccess.thecvf.com/content/WACV2022/papers/Emad_MoESR_Blind_Super-Resolution_Using_Kernel-Aware_Mixture_of_Experts_WACV_2022_paper.pdf)

[`codes/MoESR.py:29`](https://github.com/memad73/MoESR/blob/main/codes/MoESR.py#L29) 的 `estimate_kernel` 实际循环专家/旋转变换，先运行恢复结果，再由 ISE 和 KEN 选择。配置使用五档特征值和八个方向；根据对称性共享权重，源码可推导 25 套不同核专家以及 85 个估计候选执行条件，此处是源码推导，未加载权重实数核对。`options.py` 默认还有 1,000 次测试时微调。不能把它改述成一次轻量分类后一次前向。

可借鉴的实验逻辑是：专家先在类别子集学出能力，检查跨类别性能矩阵是否存在互补，然后评估无需 GT 的选择器。若各专家在所有类别上排名相同，分类器再准确也没有选专家收益。发布目录提供测试流程与权重链接；离线核专家训练没有在本次所读入口中复现。

**MoCE-IR 提供图像级路由和共享分支的真实实现，但不证明天气标签天然合适。**

论文明确采用 image-level routing，默认 Top-1；专属分支通过不同嵌入维度与窗口大小获得不同复杂度，并用计算复杂度偏置及利用率辅助损失引导分化。共同分支负责共享信息。[论文方法](https://arxiv.org/html/2411.18466v2)

源码 [`RoutingFunction:470`](https://github.com/eduardzamfir/MoCE-IR/blob/main/src/net/moce_ir.py#L470) 用全局平均池化得到每张图的门值，再加频率嵌入分支；[`AdapterLayer:388`](https://github.com/eduardzamfir/MoCE-IR/blob/main/src/net/moce_ir.py#L388) 组织四个不同容量专家。训练以 `SparseDispatcher` 按样本分配，单样本推理取选中专家，门值在全空间广播。这里的 rank 是内部专家通道维度，结合 `rank_type=spread` 随层变化，不等同于本项目 rank-4 线性 LoRA。

[`src/train.py`](https://github.com/eduardzamfir/MoCE-IR/blob/main/src/train.py) 优化整个恢复模型；README 正式训练还使用 FFT 损失及门控均衡项。因此，若同时移植其专家类型、共享分支、频率条件与损失，将无法单独检验场景专业化。当前源码的 `RoutingFunction.forward` 在 eval 模式也无条件添加随机门控噪声；做确定性路由对比时必须显式核验，不能假定 `eval()` 会关闭所有随机项。作者提供训练/测试入口及 Google Drive 权重链接，本轮仅核对源码。

共享分支不是场景专家成立的必要条件。在冻结 Harmonizer 的设置中，原主干已经提供共同能力；可以先训练共同适配器，再复制相同初始适配参数给各域，或增加域残差。但“共同适配器+域残差”会增加参数及训练阶段，须与同总预算、同有效容量的统一适配对照匹配，不能先把这个结构视作必胜方案。

**ClassSR 的可借鉴部分是分支预训练和可解释的分类判据，不是整图场景类别。**

论文先按一个参考 SR 模型的恢复难度分出简单/中等/困难图块，训练相应分支，随后联合优化分类与恢复。最终推理只运行一个分支。[论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Kong_ClassSR_A_General_Framework_to_Accelerate_Super-Resolution_Networks_by_Data_CVPR_2021_paper.pdf)

[`classSR_fsrcnn_arch.py`](https://github.com/XPixelGroup/ClassSR/blob/main/codes/models/archs/classSR_fsrcnn_arch.py) 的三条 FSRCNN 主通道为 16/36/56，分类器对图块做卷积与平均池化；训练时计算三路输出的软加权，测试时 argmax 只选一路。它的类别对应恢复难度和计算容量，不对应晴天、夜间等环境类别。使用 GT 误差建立训练阶段难度标签可以作为研究诊断；如果在测试集用 GT 误差给专家分组或选路，会引入不可部署的信息，必须禁止。

**MoE-DiffIR 和 SeD 作为边界参考即可，不优先复制网络。**

MoE-DiffIR 研究七类编码器、共 21 档压缩任务，用退化条件选择提示专家。其 [`test.py:144`](https://github.com/renyulin-f/MoE-DiffIR/blob/main/test.py#L144) 默认 `ddpm_steps=200`，实际传给采样调用；它不能直接作为单步 Harmonizer 的推理入口。训练/测试代码及权重链接已经在官方 README 中提供，但本轮未核验完整 MoE 提示实现或实际权重加载。[论文](https://arxiv.org/abs/2407.10833)

SeD 用语义特征条件化判别器，从训练监督上区分纹理分布，推理没有“类别专属 LoRA 选择器”这一结构。可借鉴其对条件分布的重视；本轮若引入判别器和对抗损失，则变成另一个研究变量。[论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_SeD_Semantic-Aware_Discriminator_for_Image_Super-Resolution_CVPR_2024_paper.pdf)

**分类依据可以超出天气；应选择与修复行为相关、从输入可获得、且有独立数据支持的条件。**

| 分类依据 | 文献依据 | 训练标签或特征是否依赖 GT | 本项目如何采用 |
|---|---|---|---|
| 环境天气/光照 | LoRA-IR 使用有监督退化类别；天气去除任务提供类别结构参考 | 类别来自已知数据源；天气/光照本身可由元数据或输入标注 | 用作解释、评测分层及有覆盖时的域监督；夜间/雨天在本任务应保留，不能直接套去天气目标 |
| 物理退化类型、强度 | MoESR 的模糊核；MoE-DiffIR 的编解码器与压缩档位 | 训练时已知合成过程参数；部署需由输入估计 | 若 SplatAD 版本/退化来源可靠，可以作为描述轴；需验证该轴是否带来专家能力互补，不能仅凭版本名称分专家 |
| 恢复难度 | ClassSR 的简单/中等/困难图块 | 初始化分组使用训练数据上的参考 SR 输出与 GT 的 PSNR；测试分类器不读取 GT | 可以给训练/验证样本做诊断；不能用测试 GT 决定类别或选择专家，也不必照搬图块粒度 |
| 退化表征聚类与多粒度类别 | UniRestorer，另见主报告的论文和源码核验 | 应基于训练侧输入特征拟合；聚类若用 GT/残差表征，只能作为训练监督，部署还需输入估计器 | 当前更值得比较的候选：整图全局退化特征分组，天气作为解释标签；先检验跨 log 可迁移性 |
| 语义内容 | SeD 的语义条件纹理监督 | 判别器训练使用真实/生成图及语义提取器；不是已验证的域专家划分 | 可检查“道路结构/目标密度”等是否混淆退化聚类；不将语义聚类直接当作恢复需求分类 |

环境类别可解释性高，但未必与最佳修复策略一致；退化表征更接近恢复任务，但也可能只编码城市、相机或资产身份。因此分组质量最终应看跨独立 log 的专家迁移矩阵，而不只看聚类可视化或天气分类准确率。专家数 K 由有效 log 支持及类别间能力冲突确定，不预先锁定四类或八类。

**针对本项目的推导与最小必要验证。以下是基于上述机制的研究建议，不是文献已证明的驾驶场景结果。**

1. 天气/光照标签用于描述域；退化与修复需求用于验证域是否值得专门学习。必须保留未知、多标签、混合条件，不能把“没有 rain 文本”当作晴天，也不能把“夜间场景”直接当作需要去暗的输入。
2. 和谐化的 GT 保留原本夜景、雨天和反射。天气去除论文的 snow/rain 标签定义不能直接变成本项目目标；否则专家可能把应当保留的环境风格去掉。
3. 先检验类别专业化是否成立：共同初始化的统一适配器与按域微调的专家银行，在类别×专家的验证矩阵上比较。记录正确域选择、统一专家、其他域专家及固定平均，不先把预算花在复杂端到端路由。
4. 若条件匹配的专家在独立采集 log 上确有互补，首轮直接以训练侧输入聚类中心完成整图 top-1 选择，并与固定及置换选择比较。只有明确降低条件编码成本，或需要训练 log 内交叉验证产生的专家适配性监督时，再训练轻量路由头；不另训分类器重复拟合同一特征的确定性簇标签。报告选择错误带来的质量损失和类内/类间 LPIPS，而非只报告分类准确率。最终执行约束以[下一轮协议](../下一轮协议.md)为准。
5. 专家数由可支持的类别及每类独立 log 决定。两位专家是否少，不能由“四专家论文更多”推断。先让 K=2/3/4 对应可验证的拆分，只有较粗域内仍存在可重复的能力冲突且有足够独立数据时才细分；不能用数千相邻帧替代独立场景覆盖。
6. 总训练样本使用次数、前向/反向次数及可训练参数均需记录。K 位专家各训练与统一模型相同步数，会使总预算扩大 K 倍；不能据此把优势归给分类。统计匹配时，还应保留每位专家实际见过的曝光数、独立场景数和更新次数，避免小类别被过度重复。
7. 固定单步时间条件与同一监督，不同时调时间步、损失、层位和专家数。先查有无专业化收益，再查路由损失，再决定是否增加专家数量；每一步都能根据验证集证据停止无收益路线。

可执行的源码核查入口为 `../evidence/sr/audit_sources.py`。该脚本只检查已保存快照的语法、内容哈希与三项关键语句，不能替代网络运行、训练复现或作者指标验证。
