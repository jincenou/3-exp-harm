# DiffusionHarmonizer 外部视觉问题核查

核查日期：2026-12-03 UTC。通过 GitHub 插件读取 NVIDIA/harmonizer 全部 open/closed issues 与 PR，再读取相关 issue 的全部评论；补查官方论文、模型卡与 NVIDIA 论坛。没有发布 issue 或向他人留言。

**外部证据支持优先检查三类现象：细节过度平滑、前景色调/阴影修复不足、视频时序抖动。证据强度不同：色调与阴影的 demo 复现差距有仓库协作者回应，时序抖动目前是用户报告；EMA 导致细节丢失仍只是提问者猜测。**

| 现象 | 一手来源与具体内容 | 当前状态及证据范围 |
| --- | --- | --- |
| 前景与环境色调融合不足；插入对象阴影弱，仍显得不贴合场景 | [Issue #5：Reproduction gap](https://github.com/NVIDIA/harmonizer/issues/5)。用户用发布的 `diffusion_harmonizer.pkl`、时间步250和 `--nontemporal` 测 McQueen 示例，报告前景色调融合和阴影弱于论文/demo；尝试其他时间步后仍有差距。 | 2026-07-21创建，当前 open，最后更新2026-09-29。仓库协作者 `daehyoungko` [确认看到同样结果](https://github.com/NVIDIA/harmonizer/issues/5#issuecomment-5051589430)，但没有公开根因或修复。该命令关闭历史，不能把它直接当作 A3 历史反馈失败的证据。 |
| 时序抖动、帧间视觉不稳定 | [Issue #3：Real data temporal inconsistent](https://github.com/NVIDIA/harmonizer/issues/3)。用户报告时序模型处理自己的真实视频时，真实感可以接受，但抖动明显。 | 2026-07-20创建，当前 open，0条评论；没有维护者确认、复现素材或已验证方案。可以列为外部报告，不能推成所有时序输出都会抖动。 |
| 平滑输出与细节丢失 | [Issue #5评论](https://github.com/NVIDIA/harmonizer/issues/5#issuecomment-5051916296)中，提问者猜测发布权重可能采用EMA，而demo可能采用即时权重，并将较平滑、细节减少作为可能表现。 | 评论明确说是猜测。协作者之前确认的是“看到相同的复现结果”，并未确认EMA原因。不能写成“官方承认EMA导致模糊”，也不能据此判断本地checkpoint是否EMA。 |
| 过度平滑与高频伪影是训练目标敏感的两类失败 | [论文第4.3节、图5](https://arxiv.org/html/2602.24096v2#S4.SS3)：作者消融显示，去掉感知监督导致过平滑，普通LPIPS产生高频伪影，多尺度感知目标改善两者。 | 这是作者对不同训练配方的消融，不是对当前发布权重必然产生棋盘格或模糊的证明。支持把“细节丢失”和“伪造高频纹理/棋盘格”分别检查。 |
| 训练配方与demo复现差距 | [Issue #5后续评论](https://github.com/NVIDIA/harmonizer/issues/5#issuecomment-5061990815)：提问者指出论文多尺度VGG目标与公开LPIPS默认配方不同，并报告自己的重训仍未达到demo效果。 | 属于用户复现报告。未提供足够训练日志来确定原因；不能将其训练结果当成我们A0–A3的结果。 |

## 搜索覆盖与去重

- GitHub REST `issues?state=all&per_page=100` 共返回13项：5个issue（#1/#2/#3/#5/#9）和8个PR（#4/#6/#7/#8/#10/#11/#12/#13），没有下一页规模的遗漏。#1是数据下载，#9是接口文件发布；视觉问题集中于#2/#3/#5。
- [#2](https://github.com/NVIDIA/harmonizer/issues/2)与#5为同一作者、同一内容；#2于2026-07-21 00:14:48关闭，5秒后#5创建。#2无评论和修复说明。两者只计一个复现案例，不能把#2已关闭写成视觉问题已修复。
- 当前仓库未启用 GitHub Discussions。8个PR属于文档、支持入口、skills或CI，未发现针对上述视觉问题的公开模型/推理修复PR。
- 关键词检索 NVIDIA 论坛的 blur/detail/shadow/temporal，找到[NuRec集成讨论](https://forums.developer.nvidia.com/t/how-to-enable-harmonizer-at-training-time-with-nurec-26-04-container/376914)：用户只笼统说非时序模式在自己数据上效果不好，随后遇到 `.pkl` 与 TorchScript 加载格式不匹配。这是补充背景，不能从中归纳具体视觉缺陷。论坛检索不等于所有帖子的穷尽审阅。

## 与本轮代码和权重的关系

本轮代码锁定在 `826c1998796e024bc82c9843b3ec515c50737573`。在线main为 `0bca99b0b6536ae8e0293dd94ab59492e5e6cd25`，比本轮代码多两个CI提交；[逐提交比较](https://github.com/NVIDIA/harmonizer/compare/826c1998796e024bc82c9843b3ec515c50737573...0bca99b0b6536ae8e0293dd94ab59492e5e6cd25)只修改 `.github/CODEOWNERS` 和 `.github/workflows/request-nvskills-ci.yml`。因此没有发现“升级到当前main即可修复这些视觉问题”的代码依据。该比较不代表Hugging Face权重版本核对；相关issues未给checkpoint SHA，无法证明其文件与本轮权重逐字相同。

[官方模型卡](https://huggingface.co/nvidia/Harmonizer#known-technical-limitations)也说明效果受输入质量与一致性影响，且不能保证修好全部伪影。由此可以保留“严重输入缺失或模糊可能残留”的检查项；对于文字/车牌改写、物体形变、双边缘、历史拖影或夜间色偏，本次没有找到独立而明确的官方issue确认，应由本地原始PNG和连续帧证据判断，不能补写为已有公认问题。

用于本轮汇报的合适表述是：**我们在本地结果中检查细节保留、色调与阴影、结构保真和时序稳定性；外部GitHub反馈提示其中的色调/阴影不足和时序抖动也值得重点复核，但具体原因与在本数据上的发生频率需要受控验证。**

结构化来源、时间与状态见 [github_sources.json](github_sources.json)。
