# 路由相关研究核验：CART、MoR-DASR、OSDEnhancer

核验日期：2026-12-01。范围为原论文、作者项目页、作者代码与权重清单；本次没有下载大权重、运行这些模型、修改 Harmonizer 或增加实验。附件中的实施建议作为研究参考，与已授权的 B0–B3 实验区分。

## CART：局部容量选择与全图退化条件不是同一件事

**版本。** arXiv:2503.17915 的 v1 是 Cat-AIR，v2（2026-09-27）改名为 CART，并扩展到复合退化。项目页将 Cat-AIR 单独标为旧版本，旧权重不能直接代表 v2。[版本记录](https://arxiv.org/abs/2503.17915)、[作者项目页](https://kongwanbianjinyu.github.io/Cat-AIR/)

**机制与数字。** §3 的局部路由为图块选择一个空间注意力专家，四个专家容量不同；全图任务特征来自瓶颈层，用于通道专家选择，训练有 multi-hot 退化标签。§4.5 / 表 4 的 CDD-11 PSNR：完整 29.95、去空间路由 29.90、去通道路由 29.56、两者均去 29.43 dB。移除分支用宽度 32 的单专家代替原宽度 [12,24,36,48] 专家，作者控制的是 FLOPs。完整训练还包含任务分类、对比、负载均衡等目标。[CART v2，§3、§4.5、表 4](https://arxiv.org/html/2503.17915v2)

**公开资源核验。** 指定 GitHub 在提交 `9f2094ea0a7c5865169ede6390fca2e344bb03cf` 下仅见网页、静态素材和 README，未见训练或推理 Python 文件。旧 Cat-AIR 有演示和模型集合；这不等于已找到 CART v2 可复现实现。[仓库树](https://api.github.com/repos/kongwanbianjinyu/Cat-AIR/git/trees/9f2094ea0a7c5865169ede6390fca2e344bb03cf?recursive=1)、[旧演示](https://huggingface.co/spaces/jiachenjiang/Cat-AIR)、[旧模型集合](https://huggingface.co/collections/jiachenjiang/cat-air)

**对本项目的判断。** 有依据考察局部与全图信息各自能提供什么，但 0.39 dB 不能解释为“简单全图池化本身的收益”。CART 全图路径还带监督、不同专家结构和训练目标。若将来只拼接局部特征与全图池化特征，属于受其启发的条件对照；应固定专家容量与条件编码预算，不把整套 CART 收益移植到 Harmonizer 结论中。

## MoR-DASR：共享秩、路由秩和零专家必须分清

核验版本为 arXiv:2511.16024v3（2025-12-02）。§3.3–3.5、§4.1：使用 SD 2.1，CLIP 图像特征与正负质量/退化提示词形成图像级条件；单个秩分量作为专家，共享秩常开，其他秩 top-k。默认名义总秩 40＝共享 8＋路由槽 32，选择 8 槽；附录 C.3 说明最终以 4 个零专家**替换**路由槽中的真实专家。训练包含 VAE 编码器适配、VSD、GAN 和退化感知均衡损失。[原文 v3，§3–4、附录 C.3](https://arxiv.org/html/2511.16024v3)

因此，按默认配置数学推算，每样本激活 4–8 个非零路由秩，加共享后为 12–16 个非零秩；40 是包括零槽的名义配置，不等于 40 个都计算的真实低秩分量。附录表 7 的 V100、128→512 单张耗时为 0.186 秒；这不能拆解出零专家自身带来多少加速。主表 DRealSR LPIPS 为 MoR 0.307、OSEDiff 0.302，也不支持“所有全参考指标均改善”。[原文 v3，表 1、表 7、附录 C.3](https://arxiv.org/html/2511.16024v3)

**资源与执行状态。** 已查论文链接，并以精确名称检索 GitHub、Hugging Face、ModelScope，未定位作者确认的官方代码或权重。此结论是本次未找到，非断言永久不存在。由于没有实现，真实稀疏 dispatch、是否先算所有秩再掩码、零槽是否分配参数、top-k 后是否再次归一化，均未核实。论文公式的稀疏和实际 GPU 少算不能混为一谈。[论文入口](https://arxiv.org/abs/2511.16024)

**对本项目的判断。** “共享 2＋可调 6、总秩 8”可作为未来独立归因问题，不能称为原 MoR 复现。它去掉了外部 CLIP、零专家及额外均衡损失，正好能集中检验共享分量是否有用，但有效性仍需本项目实测。若比较 top-k，必须同时报告名义槽数、非零总秩、激活秩、条件编码成本与实际耗时；既要有总参数相当的普通 LoRA，也要有活跃秩相当的对照。若保持软稠密调制，则不应宣称稀疏计算收益。

## OSDEnhancer：专用分支有依据，因果历史不是其原版设定

论文 v1 的 §3.2–3.4：CogVideoX 的单步时空超分，先作空间退化的单步适配，再训练时间修复 TR，最后加入空间增强 SE。TR 增量受帧间残差条件逐元素调制，SE 为另一个增量；训练阶段分别引入残差监督、DISTS、光流和无参考质量目标。§4.3 表 4 的 UDM10 结果：SE 的 LPIPS 0.251，TR-SE 0.248；对应 PSNR 25.98 与 26.44 dB。数值正确，但来自分阶段的完整时空超分配置。[原论文，§3、表 4](https://arxiv.org/html/2601.20308v1)

原式 (2)–(3) 用左右两帧插值及计算残差；§3.4 使用双向解码器。因此它不是仅依赖已生成历史的因果视频修复方案。[原论文，§3.2、§3.4](https://arxiv.org/html/2601.20308v1)

**代码和权重实际存在。** 官方仓库提交 `64dd6e56331cf7ed44e987859d47fa26b57fa662` 包含推理入口、Transformer、VAE。README 将两分支称 TC / TE，提醒 2026-06-25 修复了 VAE 配置和 Transformer LoRA 键，应使用修复后的权重；建议至少 80 GB 显存。HF 权重目录可见 Transformer 配置、两个 safetensors 分片及索引，总仓库约 12.8 GB。未下载、未运行，未宣称指标复现。[官方 README](https://github.com/W-Shuoyan/OSDEnhancer/blob/64dd6e56331cf7ed44e987859d47fa26b57fa662/README.md)、[官方权重](https://huggingface.co/W-Shuoyan/OSDEnhancer/tree/main)、[Transformer 分片清单](https://huggingface.co/W-Shuoyan/OSDEnhancer/tree/main/transformer)

**源码核验位置。**

| 核验点 | 实际代码 | 证据 |
|---|---|---|
| 残差不是历史单向构造 | `temporal_blending` 取相邻左右帧；`residuals_buliding` 对插值帧使用右帧减左帧，观测帧置零 | [pipeline，L212–252](https://github.com/W-Shuoyan/OSDEnhancer/blob/64dd6e56331cf7ed44e987859d47fa26b57fa662/pipeline/OSDEnhancer_pipeline.py#L212) |
| 掩码的实际定义 | 残差 latent 先 `abs(clamp(-1,1))`，再线性 patch 投影；投影后未接 sigmoid 或 softmax，因此不保证落在 [0,1] | [CogVideoXPatchResEmbed，L13–71](https://github.com/W-Shuoyan/OSDEnhancer/blob/64dd6e56331cf7ed44e987859d47fa26b57fa662/transformer/modules.py#L13) |
| 条件调制位置 | 图像 token 的 Q/K/V 及 FFN LoRA 增量乘残差嵌入；文本 token 增量为零 | [注意力，L112](https://github.com/W-Shuoyan/OSDEnhancer/blob/64dd6e56331cf7ed44e987859d47fa26b57fa662/transformer/modules.py#L112)、[FFN，L408](https://github.com/W-Shuoyan/OSDEnhancer/blob/64dd6e56331cf7ed44e987859d47fa26b57fa662/transformer/modules.py#L408) |
| 注意力非因果 | `scaled_dot_product_attention` 使用 `is_causal=False` | [L190](https://github.com/W-Shuoyan/OSDEnhancer/blob/64dd6e56331cf7ed44e987859d47fa26b57fa662/transformer/modules.py#L190) |
| 容量不同于本项目双 rank-4 | TC rank/alpha=128，TE rank/alpha=128 | [分支配置，L140–180](https://github.com/W-Shuoyan/OSDEnhancer/blob/64dd6e56331cf7ed44e987859d47fa26b57fa662/transformer/CogVideoXTransformer3D_STVSR.py#L140) |

**对本项目的判断。** 原文支持“共享主干中的任务专用适配器能够协作”这一研究动机，但它人为设定时空职责，与本项目不预设专家语义的路线不同。仅在未来恢复可靠同相机连续片段后，才可独立检验因果历史条件；这会是新适配方案。裸帧差同时包含相机运动、遮挡与真实动态，不可直接作为闪烁标签。引入双向输入、新解码器或专用损失都会改变本轮归因对象，不能在现有 B0–B3 中混入。

## 本轮取舍与证据边界

- **继续现有单步、冻结主干、同预算 B0–B3。** 三篇研究提供提出问题的依据，没有一篇直接证明驾驶和谐化中自适应双专家一定优于同容量适配。
- **CART 对条件来源有参考价值；MoR 对参数组织有参考价值。** 两者是不同变量，后续若需要增加对照，应分开讨论，不用扩大第一轮工作量来替代已有实验的完整评测。
- **OSD 对当前单帧归因帮助有限。** 代码可核查，但复现整条视频超分链并非验证现有单帧专家层的前置条件。
- **已完成：** 原文数字、模型设定、版本差异与可取得源码核对。**未完成且未声称完成：** 三模型推理、权重张量一致性、稀疏 kernel 核验、驾驶数据迁移有效性。
