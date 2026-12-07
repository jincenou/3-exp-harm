**面向场景条件的专家：和谐化与天气恢复文献、源码核验**

核验日期：2026-12-03 UTC。范围：官方论文、作者仓库及固定提交源码；本轮没有运行这些网络、训练新模型或下载权重。源码快照和来源在 [evidence/harmonization](../evidence/harmonization/)，文件 SHA256 见 `files.sha256`，Git 提交及 blob 身份见 `sources.json`。

**最适合借鉴的是“共同模型先学习通用能力，再按场景条件训练专属残差”的训练组织；不能把去天气任务的监督目标直接搬到本项目。** 我们的实拍 GT 在夜间仍是夜间、在雨天仍有真实雨景及反射，目标是修复重建和回插失真并保留环境。天气恢复论文通常以无雨、无雾、无雪图像为目标，这一任务差异必须保留。

| 工作 | 已核实的关键机制 | 对新任务的价值 | 核验深度与限制 |
|---|---|---|---|
| WGWS-Net，CVPR 2023 | 共同模型预训练后冻结；三类天气分别学习专属卷积残差及层级开关 | 最直接支持“共同能力 + 类别专门训练”的组织 | 已查网络、训练、测试源码；测试显式传天气 flag，未提供本项目所需的自动场景选择证据 |
| BargainNet，ICME 2021 | 从背景区域提取成像域编码，引导前景协调 | 支持用可观察的环境成像条件作为条件表示 | 已查编码器、前向、评测和评分代码；不是类别专家，背景 GT 使用方式不能照搬 |
| DoveNet，CVPR 2020 | 用前景/背景域一致性判别训练协调模型 | 提醒类别标签不能替代实际协调质量判据 | 已查核心模型源码；一个生成器，不是天气专家库 |
| LDR，CVPR 2024 | 以视觉语言退化先验控制专家 | 支持类型与严重程度联合描述；论文/实现的路由粒度需区分 | 已查作者源码；公开模型依赖预存先验，专家选择实现与论文逐像素表述存在差别 |
| CFANet，2026-11 预印本 | 整图非互斥天气权重，共享适配器 + 雨/雾/雪私有适配器 | 非互斥条件适合“夜间且下雨”这类组合，不必硬切互斥类别 | 已核对论文方法；作者 repo 在本次两次 GitHub 读取中返回 404，未核实实现或权重 |

**WGWS-Net：可借鉴按域专门训练，但必须单独解决推理时的类别判断。**

[论文](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhu_Learning_Weather-General_and_Weather-Specific_Features_for_Image_Restoration_Under_Multiple_CVPR_2023_paper.pdf)提出两阶段学习通用与天气特定参数。[作者仓库](https://github.com/zhuyr97/WGWS-Net)固定提交为 `66f08132126309bda8304261b294c647c9abf59a`。

源码核验：`Network_Stage2_K1_Flag.freeze_conv` 建立三组零初始化的 1×1 残差，每组带一个可学习 indicator，原卷积权重冻结；整图 flag 决定对应残差的贡献。第二阶段训练加载第一阶段权重，并冻结名字不含 B1/B2/B3 的参数。三个天气数据 batch 分别以 one-hot flag 前向、计算重建损失并更新。测试脚本也根据已知天气数据集手动传 flag。

对应证据：[网络第 33 行](https://github.com/zhuyr97/WGWS-Net/blob/66f08132126309bda8304261b294c647c9abf59a/networks/Network_Stage2_K1_Flag.py#L33)、[冻结与初始化第 218 行](https://github.com/zhuyr97/WGWS-Net/blob/66f08132126309bda8304261b294c647c9abf59a/training_Setting1_wDP_Stage2.py#L218)、[按类别训练第 308 行](https://github.com/zhuyr97/WGWS-Net/blob/66f08132126309bda8304261b294c647c9abf59a/training_Setting1_wDP_Stage2.py#L308)、[测试 flag 第 166 行](https://github.com/zhuyr97/WGWS-Net/blob/66f08132126309bda8304261b294c647c9abf59a/testing_model_Seting1.py#L166)。

迁移判断：保留其“同一个共同起点、按条件训练不同增量”的思想，用现有 Harmonizer 的 LoRA 替代卷积残差即可形成可检验方案。暂不移植深度损失、层位置搜索或整套天气恢复网络。类别已知的专家结果与输入图像预测类别的结果分开报告，前者不能直接证明自动路由有效。

**BargainNet：成像域表示与天气类别专家是不同概念。**

[论文](https://arxiv.org/abs/2009.09169)将背景成像条件作为协调参考，使用域编码器和 triplet 训练。[作者仓库](https://github.com/bcmi/BargainNet-Image-Harmonization)固定提交 `b184639cfe8967cdf2b0dede926172a518cf88ea`。编码器 `StyleEncoder` 利用 partial convolution 和全局平均池化提取区域编码；生成器接收 RGB、mask 及扩展后的编码图。没有独立的白天/夜间专家。

关键移植风险：发布实现的 `BargainNetModel.forward` 使用 `self.netE(self.real, self.bg)` 提取背景码；`test.py` 也调用同一前向。在原前景合成任务中，合成图与实拍目标的背景通常保持一致；在我们的重建背景已经退化的配对中，直接用这个路径会把实拍背景信息泄漏给模型。若借鉴，只能从部署时可获得的 input 背景或整图提取条件。其独立 `predict_harmony_score.py` 确实只用输入 composite 与 mask 提取两个区域编码。

证据：[主前向](https://github.com/bcmi/BargainNet-Image-Harmonization/blob/b184639cfe8967cdf2b0dede926172a518cf88ea/models/bargainnet_model.py#L272)、[独立评分器](https://github.com/bcmi/BargainNet-Image-Harmonization/blob/b184639cfe8967cdf2b0dede926172a518cf88ea/predict_harmony_score.py)。这个编码器是否能描述驾驶重建退化仍需域内验证，不能仅凭预训练评分数值替代 LPIPS 或人工判断。

**DoveNet：提供域一致性的任务定义，不提供天气专用专家训练。**

[论文](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cong_DoveNet_Deep_Image_Harmonization_via_Domain_Verification_CVPR_2020_paper.pdf)与[官方代码](https://github.com/bcmi/Image-Harmonization-Dataset-iHarmony4)固定提交 `b437fa80c67b34a1e536b503e32348f9cc6fc45b`。`DoveNetModel.forward` 用 composite+mask 生成输出；训练判别器同时判断图像真实性及前后景特征一致性，GT 用于损失/判别训练。测试只加载 G，不存在按天气选择多个专家的步骤。[源码](https://github.com/bcmi/Image-Harmonization-Dataset-iHarmony4/blob/b437fa80c67b34a1e536b503e32348f9cc6fc45b/DoveNet/models/dovenet_model.py)

迁移判断：可以借其“协调取决于前后景关系”的解释，但本轮应保持既有损失，不能为了场景分类额外加入对抗损失后把增益归给专家。此类前后景域表述不能被统计为已经验证过的整图天气 MoE。

**LDR：先验与专家结合有参考价值，公开代码不能按论文示意图直接认定。**

[CVPR 2024 论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Yang_Language-driven_All-in-one_Adverse_Weather_Removal_CVPR_2024_paper.pdf)用预训练视觉语言模型提取退化类型及程度，再进行专家处理。论文方法描述的是逐像素 Top-K 选择。[作者仓库](https://github.com/noxsine/LDR)固定提交 `af90be30bfd851e25755119fa3037dc3bcc757f5`。

源码显示 `EX` 含 12 个不同卷积候选，`topk=4`；将条件池化为 12 维再取 Top-K，且使用 `topk_indices[0]` 为整批选卷积；选出的输出拼接后再卷积，没有按每个像素独立分派卷积。这是当前发布代码的事实，不对作者完整训练实现作推测。数据加载器从 `weather/*.npy` 读取预存条件；公开树和 README 没有给出完整 VLM 先验生成训练链，`src/Readme` 提供权重与先验下载链接，本轮未下载或验证文件。

证据：[EX 实现](https://github.com/noxsine/LDR/blob/af90be30bfd851e25755119fa3037dc3bcc757f5/src/basicsr/models/archs/module.py#L8)、[条件加载](https://github.com/noxsine/LDR/blob/af90be30bfd851e25755119fa3037dc3bcc757f5/src/basicsr/data/paired_image_dataset.py#L94)、[发布说明](https://github.com/noxsine/LDR/blob/af90be30bfd851e25755119fa3037dc3bcc757f5/src/Readme)。

迁移判断：可借类型和严重程度共同描述的思路；首轮没有必要增加在线大 VLM、文本先验缓存或不同卷积搜索。若以后使用 VLM 分类，分类必须只读输入图像，并保存失败、未知类别与置信度，不能用目标图推导专家选择。

**CFANet：整图共享与私有适配非常贴题，但目前只能作为论文层面的设计参考。**

[论文 v1](https://arxiv.org/html/2611.29257v1)于 2026-11-22 提交，明确使用浅层特征全局池化、MLP、三个 sigmoid 预测整图雨/雾/雪权重，在各块共享这些权重；一个共同适配器恒开启，三个私有适配器可同时激活。训练还使用 multi-hot 类别监督、组合一致性和正交损失。其私有适配器含卷积和非线性，并不是线性 LoRA。

本次官方链接 `https://github.com/wenchao-tech/CFANet-main` 的 repository 和 contents API 均返回 404；只能确认当前连接下无法读取，不能认定仓库从未存在。未核实代码、权重或复现实验。可借非互斥标签/共享能力这一组织形式，不能同时引入其颜色模块、新损失和正交项后称作单一专家变量验证。

**补充代码排查：MoFME 的专家数量不构成我们必须扩大专家库的依据。**

[MoFME，AAAI 2024](https://arxiv.org/abs/2312.16610)用共享变换加特征调制节省多专家参数。官方 [RoyZry98/MoFME-Pytorch](https://github.com/RoyZry98/MoFME-Pytorch)提交 `2e1367aea8c4adeb57e7603c3d61316326b32125` 中，脚本扫描 4/8/16 专家与 Top-2/4，路由张量为 `[B,N,E]`，仍是 token 粒度。`film.py` 可见专家索引把前面的激活层计入分支、训练期反复调用确定性的 router 等待运行核验的问题；本轮仅作源码观察，不宣称已经复现这些实现或数值问题。专家数来自其多天气任务规模及参数化，不能直接推出驾驶数据需要 8 或 16 专家。快照见 `mofme_film.py`、`mofme_script.sh`。

**对下一轮实验的具体建议（根据以上来源形成的本项目判断，非文献已证实结果）：**

1. 先按光照、天气等可核验条件形成多标签清单，保留未知；以 log 独立计数检查每个拟训练域是否足够覆盖 train/val/test。不要把“描述未写雨”自动标成晴天。
2. 在同一共同适配起点上建立条件专用 LoRA，用类别相关数据训练，使差异化来自真实数据组织。用“每类专家×每类留出数据”的交叉质量矩阵检验专长，而不是靠门控热图证明分工。
3. 先比较统一适配与已知类别选择，确认存在专业化收益，再投入自动路由。类别选择、无 GT 图像路由、固定混合需分别报告；GT 最优专家仅为事后上限。
4. 专家数由有足够独立采集 log 的可区分类别决定。类别少并不意味着两专家一定太少；扩到四或更多应同时记录总参数、每次激活参数、总样本使用量和每类训练遍数，防止把预算增加当分工收益。
5. 本轮固定 Harmonizer 时间步和单步调用；保持真实夜间/雨天目标外观。只有验证集出现稳定跨域互补时，再考虑复合条件的软组合。整图选择的收益不能引用旧空间门控实验替代。

核验状态：WGWS、BargainNet、DoveNet、LDR、MoFME 已完成固定提交的静态源码核对；CFANet 仅论文核对。所有方法均未在本轮执行模型推理或训练。没有使用作者表格数值代替本项目效果。
