# 条件 LoRA 与专家组合：DOD、ABAIR、DARE 核验

核验日期：2026-12-01。此次只查原论文、作者项目页、作者仓库及发布清单，没有运行这三个模型，也没有改动当前训练。附件里的扩展实验清单作为研究参考；本笔记提出的新增对照尚未执行。

## 直接影响本项目设计的结论

1. **最值得补充研究的是同条件的 rank-8 逐通道缩放适配器。** 双 rank-4 软门控可以精确重写成 rank-8 的分组通道缩放。因此，后续要检验的是分组参数化、门控约束和学习偏置的效果，不能仅凭分支数量与热图宣称得到一种全新的函数类。
2. **DOD 原版不是逐位置路由。** 作者代码将额外 DDPM 编码器特征池化成整图条件，并按网络块产生低秩通道仿射参数。项目若改为与 B3 相同的局部条件，属于受 DOD 启发的条件适配对照，不能称为完整 DOD 复现。
3. **ABAIR 的专家先按已知退化任务分别训练。** 其组合器使用退化类别监督，并输出整图权重。它回答的是已形成能力能否组合，与本轮不预设功能、联合学习双专家的问题不同。
4. **DARE 的三个分支同时相加，但不是三个独立 sigmoid 标量门。** 当前源码使用三张整图低秩调制矩阵，每分支 rank 32，还有额外条件估计器与内容增强模块。其整体表现不能直接证明本项目的独立 sigmoid 比 softmax 好。

## 版本与公开资源

| 工作 | 本次锁定版本 | 实际资源及边界 |
|---|---|---|
| DOD | arXiv:2508.03373v1；仓库 `52b90e056021d145e72ffb92e76b388b7055bb8b`，2026-07-08 | 有训练、推理源码；README 有作者预训练权重 Drive 链接。本次仅核实链接存在，未下载、未检查权重内容及可用性。 |
| ABAIR | arXiv:2411.18412v2；仓库 `ab35a6f624aa196e5cb0534158b687d2840ef922`，2025-03-17 | 此提交只有 README、LICENSE、.gitignore；README 及项目页仍标注代码/权重待发布。当前官方资源不能支持源码级复现。 |
| DARE | ACM MM 2025，DOI 10.1145/3746027.3755853；仓库 `5ff0ade571c436902ea5f24762b793dba33f1119`，2026-08-05 | 有训练、推理源码及两个条件估计器文件；README 未提供最终 DARE 恢复权重下载链接。ACM 正文/PDF 本次访问失败，论文只核实出版信息与摘要；公式实现依据作者源码。 |

原始入口：[DOD 论文](https://arxiv.org/html/2508.03373v1)、[DOD 固定版本 README](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/README.md)、[DOD 权重链接](https://drive.google.com/drive/folders/1O0BKy9qfWKwJrLwkIl3mG9xx_Z7NLkm-?usp=sharing)；[ABAIR 论文](https://arxiv.org/html/2411.18412v2)、[作者项目页](https://aba-ir.github.io/)、[ABAIR 固定版本仓库](https://github.com/davidserra9/abair/tree/ab35a6f624aa196e5cb0534158b687d2840ef922)；[DARE 出版页](https://doi.org/10.1145/3746027.3755853)、[DARE 固定版本 README](https://github.com/csmty/DARE/blob/5ff0ade571c436902ea5f24762b793dba33f1119/README.md)。

## DOD：条件来自额外编码器，仿射作用于低秩通道

论文 §3、式 (3)–(5) 的条件适配为

\[
\Delta h=B\bigl(\gamma(c,p_i)\odot Ah+\beta(c,p_i)\bigr),
\]

其中 \(c\) 为退化条件、\(p_i\) 为块标识。论文完整框架还包含多任务特征提取 MFM、单步恢复 PLA 和细节增强 DEM；不是单独替换一个 LoRA 层。阶段一包含重建、感知和分布匹配训练，阶段二训练细节增强。表 4 在启用 DEM 时，加入 CLoRA 的 PSNR 从 31.83 到 31.87、DISTS 从 0.0666 到 0.0626，支持该配置下条件化有帮助，但不能推出双专家必然胜出。[原文 §3、表 4](https://arxiv.org/html/2508.03373v1)

作者当前代码进一步明确了以下细节：

| 核验项 | 实际实现 | 源码位置 |
|---|---|---|
| 仿射公式 | 实际为 \(B[((1+\gamma)\odot Ah)+\beta]\)，保留 PEFT 缩放。论文的 γ 与代码的 1+γ 要区分。 | [model_qkv.py，L15–74](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/model_qkv.py#L15) |
| 条件来源 | 另外加载 `256x256_diffusion_uncond.pt`，在 t=0 提取 1024 通道特征，随后全局平均池化。它不是恢复 UNet 本层特征。 | [test.py，L88–114](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/test.py#L88)、[L160–168](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/test.py#L160) |
| 粒度与参数共享 | 图像条件与块 embedding 融合得到 2r 参数；同一块的各空间位置共用 γ、β。 | [osediff.py，L239–259](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/osediff.py#L239)、[L324–347](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/osediff.py#L324) |
| 实际覆盖范围 | 仿射只在 Linear LoRA 路径启用；卷积 LoRA 在这条函数中没有同样的仿射。 | [model_qkv.py，L59–69](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/model_qkv.py#L59) |
| 冻结与单步 | 训练开关还放开 UNet `conv_in`；恢复 UNet t=999 调用一次，但另外还有条件编码器前向。 | [osediff.py，L293–352](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/osediff.py#L293) |
| 训练成本 | 代码有生成器和分布匹配正则器；默认 `max_train_steps=100000` 是当前入口默认值，不能当作已验证的论文最终预算。 | [train.py，L81](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/train.py#L81)、[L194](https://github.com/tonia86/DOD/blob/52b90e056021d145e72ffb92e76b388b7055bb8b/train.py#L194) |

因此，本项目强对照应复用 Harmonizer 当前层特征、t=250、损失与更新预算，仅借条件仿射运算；不引入 DOD 的额外 DDPM、DEM 或分布匹配训练。原文单次恢复 UNet 调用不意味着整条链只有一次大网络前向；端到端耗时应包含条件提取。

## 双 rank-4 与条件 rank-8 的关系：本项目的代数推导

假设本轮线性专家无额外非线性、无独立随机 dropout：\(E_i(h)=B_iA_i h\)，且缩放常数已吸收到表达式中。构造

\[
A=\begin{bmatrix}A_1\\A_2\end{bmatrix},\qquad
B=\begin{bmatrix}B_1&B_2\end{bmatrix},\qquad
s_p=(g_{1,p}\mathbf1_4,\ g_{2,p}\mathbf1_4).
\]

则精确有

\[
g_{1,p}E_1(h_p)+g_{2,p}E_2(h_p)
=B\,\operatorname{diag}(s_p)\,Ah_p.
\]

- B1 对应 \(s_p=0.5\mathbf1_8\)，等价于静态 rank≤8 LoRA。
- B2 对应 \(s_p=a_p\mathbf1_8\)，是在同一低秩残差上作空间强度控制。
- B3 对应两组各 4 个通道共享缩放，是分组条件 rank-8。
- 同条件、同输出范围的 8 通道独立缩放，可以包含上述分组缩放。但**原版 DOD 的整图池化条件与 B3 的逐位置条件不同**，不能据此宣称原版 DOD 整体严格包含 B3。还需区分有限条件头结构、激活函数及训练参数化。

这些等价关系不要求专家学成相同方向，也不否认分组结构可能改善优化与泛化；它们限定的是“多专家”标签本身可以支持多强的机制结论。

**Shift 必须单列。** 加入 \(B\beta(c)\) 后多出位于 B 列空间内的条件偏置：对固定条件 c，即使 h=0，也可以得到非零适配残差。纯乘法式低秩调制没有此项。因此“8 通道 scale”和“8 通道 scale+shift”应分开；若直接将后者与 B3 比较，差异同时包含更细调制、条件偏置和更多条件头参数。实际 c 由 h 生成时，零输入结论还取决于条件头的偏置，但固定条件下的算子区别仍成立。

**数值与优化公平性。** B1 两条 rank-4、各自 α/r=1、外部乘 0.5。若直接堆叠 A、拼接 B，普通 rank-8 应取 α/r=0.5（如 α=4），才能保持相同缩放。把 0.5 吸收进不同矩阵虽能保持初始函数，却未必保持相同梯度及 AdamW 轨迹；“B 都置零”本身不足以证明训练等价。无需为了给同一个函数换名字重跑 B1，应先作参数映射及数值核验。

**参数预算。** 以本项目四个 5120→1280 层、总 rank 8、条件头直接读取 5120 维特征为例，基础 LoRA 共 204,800 参数；2 输出门控再加 40,968，8 输出缩放头再加 163,872，16 输出仿射头再加 327,744。于是总量分别为 245,768、368,672、532,544。相同 rank 不代表相同训练参数。若后续开展强对照，应采用共同的条件编码接口，明确报告编码器与输出头各自预算，并把“固定 rank”与“总参数接近”的比较分别解释，不能用闲置参数凑容量。

## ABAIR：先形成任务能力，再用整图分类器组合

论文 §3 分三阶段：先用合成退化及 Degradation CutMix 训练基础修复能力；再冻结主干，为不同已知退化分别训练 LoRA；最后冻结各适配器，训练退化估计器进行选择或加权。式 (1) 可写成

\[
W'=W+\sum_n p(n\mid x) B_nA_n.
\]

这里的 p 是整图任务概率；附录 D 的估计器以卷积、池化和全局池化产生类别输出，使用类别交叉熵。第一阶段存在像素级退化分割监督，并不意味着最终组合器逐像素路由。论文表 1 的平均 PSNR 软混合 31.25、硬选择 31.24；表 2 三任务软混合 33.18、硬选择 33.21，因此其结果不支持“软混合始终优于硬选择”。[原文 §3、§4、附录 D、表 1–2](https://arxiv.org/html/2411.18412v2)

**预算与监督边界。** 基础预训练、各任务专家独立训练及估计器训练都应计入方法成本；不能只把最后组合阶段与 B3 的 1500 次更新相比。论文给出 4 张 A40、batch 4、384 patch 等设置，但本次未核实各阶段完整总步数，官方仓库又缺少配置，所以不能声称预算已对齐。来源可靠的退化标签是它额外使用的信息，不能把插入 mask 自动解释成背景伪影/资产不协调标签。

**项目价值。** 如果将来有可追溯来源的专属数据和真实复合测试样本，可以独立研究“先专门学习，再组合”。若只保留现有混合 pair、用重建损失学习路由，应明确写成新适配方案。该路线不需要成为当前 B0–B3 的前置条件，也不能在未取得源码与权重时写成已完成 ABAIR 复现。[官方发布状态](https://github.com/davidserra9/abair/blob/ab35a6f624aa196e5cb0534158b687d2840ef922/README.md)

## DARE：三个条件矩阵共同调制，不是逐位置专家竞争

出版摘要描述了低照度超分中的退化感知适配和内容增强。正文及消融表本次未取得，不摘录未核实的公式编号或成绩。[作者论文出版页](https://doi.org/10.1145/3746027.3755853)

本次固定源码可明确如下计算链：

1. 冻结 SCI 输出照明图，冻结 DEResNet 输出模糊、噪声两个整图标量。[degradation_estimator.py，L215–241](https://github.com/csmty/DARE/blob/5ff0ade571c436902ea5f24762b793dba33f1119/src/degradation_estimator.py#L215)
2. 照明图经卷积、8×8 池化与线性层成为 r×r 矩阵；模糊、噪声标量各经固定 Fourier 特征和 MLP 得到各自 r×r 矩阵。三个矩阵均为整图条件，并赋给各适配层，不是每个位置一组路由概率。[dare.py，L66–89](https://github.com/csmty/DARE/blob/5ff0ade571c436902ea5f24762b793dba33f1119/src/dare.py#L66)、[L243–312](https://github.com/csmty/DARE/blob/5ff0ade571c436902ea5f24762b793dba33f1119/src/dare.py#L243)
3. 每个分支先 A 降维，再在低秩空间乘完整矩阵 M，最后 B 升维；三个分支直接相加。按行 token 记号，源码为 \(\Delta Y=\sum_j s_j(XA_j^T)M_jB_j^T\)，其中 \(s_j\) 是 PEFT 缩放。没有专家概率 softmax，也没有逐位置 sigmoid 标量。矩阵可产生通道耦合及正负变化。[model_utils.py，L34–60](https://github.com/csmty/DARE/blob/5ff0ade571c436902ea5f24762b793dba33f1119/src/model_utils.py#L34)
4. 当前代码每条分支 rank=32，总 rank=96，VAE encoder 和 UNet 都有适配；另有 wavelet prior 和内容增强模块，UNet 仍调用一次。恢复权重读取要求 `conditioning_version=global_matrices_v1`，不能假定任意旧 checkpoint 兼容。[dare.py，L25–123](https://github.com/csmty/DARE/blob/5ff0ade571c436902ea5f24762b793dba33f1119/src/dare.py#L25)、[L314–331](https://github.com/csmty/DARE/blob/5ff0ade571c436902ea5f24762b793dba33f1119/src/dare.py#L314)

当前 README 默认 20,000 步、每卡 batch 1、lr=2e-5，并列出 MSE、DWT、LPIPS 及可选 GAN 项；这是**当前代码配方**，未与论文正文逐项对齐。仓库中的 `assets/mm-realsr/de_net.pth` 与 `medium.pt` 是条件估计器资产，不是最终超分权重。README 推理命令中的 `model_20000.pkl` 是待用户提供路径，不能算下载链接。[固定 README](https://github.com/csmty/DARE/blob/5ff0ade571c436902ea5f24762b793dba33f1119/README.md)、[资产目录](https://github.com/csmty/DARE/tree/5ff0ade571c436902ea5f24762b793dba33f1119/assets/mm-realsr)

对本项目的直接启发仅是允许多种条件共同影响恢复；要归因“竞争还是同时激活”，仍应在相同条件、相同 rank、相同损失的 Harmonizer 中单独比较。夜间驾驶图像的目标可能本就应保持暗，因此不能把低照度识别或亮度提升当成恢复正确性的代理。

## 可执行的研究优先级，不变更本轮训练

- 先完成现有 B0–B3 的同集评测。B3−B2 是独立分组调制相对共享强度的收益；B1−B0 是数据适配收益。二者含义不同。
- 如需增强机制结论，优先增加与 B3 **同条件来源、同插入层、同总 rank** 的逐通道 scale-only 对照，再单列 shift。比较训练参数、运算与总耗时；不从原 DOD 搬来额外编码器或损失。
- 专家消融、交换/固定路由与逐场景结果可检验输入相关调制是否有实际贡献。热图和分支命名不能单独证明背景/资产语义分工。
- ABAIR 风格的专属训练需要数据来源和监督依据；DARE 的完整矩阵、额外估计器及 rank-96 配置不是当前同预算强对照。两者可作为后续独立实验线，不与本轮门控变量同时改变。

状态：原论文/官方源码机制核验已完成到上述范围；三个整模型推理、权重张量回读、作者指标复现和 Harmonizer 新对照训练均未执行。DARE 正文访问与最终模型权重、ABAIR 官方实现是明确未取得项。
