# 实际视觉复查：固定样例与指标退步候选

日期：2026-12-02。审查者为 AI，模型名称可见，属于非盲定性复查，不是人工偏好实验。本文记录子任务实际查看的 16 张预定固定样例、7 张 B3 相对 B2 指标退步候选，共 23 张；其余 8 张固定样例和 1 张退步候选由主任务另行复查。未检查全部 1,635 张测试图，不能将这里的现象外推为数据集发生率。

使用已有 1920×210 的六列拼图（Input、B0、B1、B2、B3、GT），并进一步查看四个样例的已有资产 ROI PNG；棕色 SUV 样例逐张看了 Input/B0/B1/B2/B3/GT 的原评测分辨率裁剪。没有生成或修改图像、改变样本清单或重算排除后的分数。

## 可以支持的观察

- B2 与 B3 在这些样例的显示尺度上难以稳定区分；这不代表输出逐像素相同。尤其指标选出的退步样例，很多没有肉眼明确的新损坏，不应放大很小的指标差。
- B0 已能修复部分粗渲染问题，例如车身表面、车轮轮廓和车底接地。B1–B3 的常见变化是车身更灰、边缘更软；一些图出现灰色晕边或保留半透明残影，不能把 LPIPS 改善一律解释为清晰度或细节恢复。
- 保留样例仍有输入资产与 GT 的标识、形状、投影轮廓不对应。红黑标识厢货与 GT Ryder 厢货、邮政车驾驶室轮廓、黑色高车身资产与 GT 较低车身等尤为明确。全参考误差因此混合了修复质量和内容差异。本文保留这些样例，不据此事后删测试样本。
- 雨滴式遮挡、白车残影、湿路面反光缺失等在部分输出中仍然存在。当前图像不足以证明两个专家分别学会背景/资产语义职责。

## 逐图记录

| 集合/场景 | 样例 ID | 实际观察 |
|---|---|---|
| fixed/scene-0018 | [0f8eaee03f35625699ff715f2cba199d](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0018_0f8eaee03f35625699ff715f2cba199d.jpg) | 蓝色车在 B1–B3 中比 B0 降低对比、边缘变软；道路和护栏大结构接近，未见 B3 单独恢复的新细节。 |
| fixed/scene-0018 | [1eddc32e9aaa4688beec826218c8fb49](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0018_1eddc32e9aaa4688beec826218c8fb49.jpg) | 蓝色车和白色 MPV 在 B1–B3 中色调更灰、轮缘更软；GT 车身外观、细节与回插资产并非精确一致。 |
| fixed/scene-0018 | [6f20d6747e4945a27ffe784c2bd2c1ff](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0018_6f20d6747e4945a27ffe784c2bd2c1ff.jpg) | 道路、树木、工程车和白货车的结构在四模型间总体近似，B0 相对输入有边缘整理，B2/B3 未见稳定可辨差别。 |
| fixed/scene-0018 | [88a2585b101611dd70b625b13fb35de1](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0018_88a2585b101611dd70b625b13fb35de1.jpg) | 建筑标牌和草地主要呈细微色调及纹理变化；未见 B3 相对 B2 明确的结构修复优势。 |
| fixed/scene-0103 | [5152d83cf94ffff354fd77377f0fd6d9](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0103_5152d83cf94ffff354fd77377f0fd6d9.jpg) | 前方黑车在 B0 中较锐，B1–B3 中变灰变软；原分辨率 ROI 显示车头轮廓、车窗和 GT 存在差异，不能把趋向灰暗等同于细节恢复。 |
| fixed/scene-0103 | [6c1f7035a8a0fdec80b833780bbfc859](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0103_6c1f7035a8a0fdec80b833780bbfc859.jpg) | 白 SUV 在 B0 中边缘鲜明，B1–B3 车窗、车尾和轮缘更柔；右前景原有车辆重建模糊仍可见，GT 的反光、轮廓更清楚。 |
| fixed/scene-0103 | [b69770d8e3260a0abac0b78a5bbf506f](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0103_b69770d8e3260a0abac0b78a5bbf506f.jpg) | 前景银色 MPV 在所有输出中仍偏软，右侧白车残影未消除；背景较细微的改动不足以区分 B2/B3，GT 前景车身细节更清楚。 |
| fixed/scene-0103 | [c06a891f7466675e268781fcc405dbd5](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0103_c06a891f7466675e268781fcc405dbd5.jpg) | 左侧银色车在 B1–B3 中明显降低对比并柔化，建筑和道路主结构稳定；GT 车身反光和细节未被完整恢复。 |
| fixed/scene-0345 | [18145f51037ce8c28248984da82c4b59](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0345_18145f51037ce8c28248984da82c4b59.jpg) | B0 相对输入整理了大巴表面和轮廓；B1–B3 更软，右侧小车也变灰；GT 大巴与右侧车的外观和位置不能由这组输出视为精确还原。 |
| fixed/scene-0345 | [24234f489233ef51a80236e25d5a3471](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0345_24234f489233ef51a80236e25d5a3471.jpg) | 原分辨率 ROI 确认 B0 为悬浮感棕色 SUV 补出车底暗部并整理轮缘；B1 变软，B2/B3 车头、车顶、前后轮周出现更明显的灰色晕边。GT 的投影轮廓和轮距比例仍不同。 |
| fixed/scene-0345 | [6d249cbe4df2a9781f42d7482d0dd528](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0345_6d249cbe4df2a9781f42d7482d0dd528.jpg) | B0 相对输入使前景黑车轮廓较完整，B1–B3 降低对比；远处跑车与 GT 的位置及外观仍有差别，B2/B3 难分。 |
| fixed/scene-0345 | [7c5b74d197ce9abe8b30e7721ec65e4f](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0345_7c5b74d197ce9abe8b30e7721ec65e4f.jpg) | B0 清理右侧大巴的脏污式渲染纹理；适配组左侧轿车更灰且边缘变软，未见 B3 独有的车身或背景细节恢复。 |
| fixed/scene-0637 | [4523caf39e5e1fa61941df8b918397cf](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0637_4523caf39e5e1fa61941df8b918397cf.jpg) | 原分辨率 ROI 显示 B0 明显整理邮政车车身和车轮，B1–B3 又出现较柔的轮缘与半透明残影；输入驾驶室、logo 和车身投影轮廓与 GT 不同。 |
| fixed/scene-0637 | [454683c1bf6858d531742bd682687765](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0637_454683c1bf6858d531742bd682687765.jpg) | 左侧白厢货在适配组比 B0 更软；GT 湿路面反光和近景细节在四模型中均未充分还原，不能据此认定背景已修好。 |
| fixed/scene-0637 | [5d63ed0447208df1f2a501cc94949168](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0637_5d63ed0447208df1f2a501cc94949168.jpg) | 车身输入和所有输出的红黑标识明显不同于 GT 的 Ryder 标识；B0 较锐，适配组柔化，背景门窗仍模糊。身份/纹理不一致会影响全参考误差的解释。 |
| fixed/scene-0637 | [b488346d90a0ea3d2ee9cd4e6bc07e45](/mnt/ojc/workplace2/dh_moe/results/fixed/scene-0637_b488346d90a0ea3d2ee9cd4e6bc07e45.jpg) | 输入的大块雨滴式遮挡和近景车重影在输出仍明显；GT 湿路面反射、车辆结构更具体，B2/B3 无可稳定辨认的差异。 |
| regressions/scene-0018 | [0f9f9c024280a0be46c6eade0affd514](/mnt/ojc/workplace2/dh_moe/results/regressions/scene-0018_0f9f9c024280a0be46c6eade0affd514.jpg) | 工程车、护栏和白货车之间主要是轻微纹理/亮度变化；B2/B3 在拼图上难分，不能将微小指标退化描述为明显视觉损坏。 |
| regressions/scene-0018 | [22d221e510c5ecd4cee013ddd26eb720](/mnt/ojc/workplace2/dh_moe/results/regressions/scene-0018_22d221e510c5ecd4cee013ddd26eb720.jpg) | 原分辨率 ROI 显示输入为较高车身和方窗的黑色资产，GT 车身更低、窗线和前部轮廓不同；B0 整理接地，B1–B3 变灰变软，B2/B3 难分。 |
| regressions/scene-0018 | [2e7e2a0834464aa85e7cdc555944c0f5](/mnt/ojc/workplace2/dh_moe/results/regressions/scene-0018_2e7e2a0834464aa85e7cdc555944c0f5.jpg) | 与同场景工程车视角近似，四输出主结构接近；B2/B3 无明显可辨差别，GT 的工程细节仍更具体。 |
| regressions/scene-0018 | [34fa711404f3028733ca801460e970dc](/mnt/ojc/workplace2/dh_moe/results/regressions/scene-0018_34fa711404f3028733ca801460e970dc.jpg) | 黑色资产和右侧蓝车在适配组较 B0 暗且软，主路面保持；B2/B3 难以肉眼稳定区分。 |
| regressions/scene-0018 | [692f64c4b9010c09248b8bb50f37fc8b](/mnt/ojc/workplace2/dh_moe/results/regressions/scene-0018_692f64c4b9010c09248b8bb50f37fc8b.jpg) | 蓝色车和白 MPV 的适配组更灰且边缘更柔；GT 中相应车辆的外观细节不同，B2/B3 难分。 |
| regressions/scene-0018 | [9b8932cf8562437410c31563ff2b6ca0](/mnt/ojc/workplace2/dh_moe/results/regressions/scene-0018_9b8932cf8562437410c31563ff2b6ca0.jpg) | 左侧白 MPV 在 B1–B3 中车身和轮周变软，前景护栏及挖掘机形状大致保持；GT 车辆细节不同，B2/B3 无稳定可辨差别。 |
| regressions/scene-0018 | [b7165afeb23d3ea88c8e1c368acca12e](/mnt/ojc/workplace2/dh_moe/results/regressions/scene-0018_b7165afeb23d3ea88c8e1c368acca12e.jpg) | 蓝车、黑车及白 MPV 在适配组降对比并柔化，GT 对应车身细节和投影并非完全一致；B2/B3 在拼图上近似。 |

## 原分辨率复查入口

- `24234f489233ef51a80236e25d5a3471`：[Input](/mnt/ojc/workplace2/dh_moe/results/asset_crops/24234f489233ef51a80236e25d5a3471/Input.png), [B0](/mnt/ojc/workplace2/dh_moe/results/asset_crops/24234f489233ef51a80236e25d5a3471/B0.png), [B1](/mnt/ojc/workplace2/dh_moe/results/asset_crops/24234f489233ef51a80236e25d5a3471/B1.png), [B2](/mnt/ojc/workplace2/dh_moe/results/asset_crops/24234f489233ef51a80236e25d5a3471/B2.png), [B3](/mnt/ojc/workplace2/dh_moe/results/asset_crops/24234f489233ef51a80236e25d5a3471/B3.png), [GT](/mnt/ojc/workplace2/dh_moe/results/asset_crops/24234f489233ef51a80236e25d5a3471/GT.png)
- `5152d83cf94ffff354fd77377f0fd6d9`：[comparison](/mnt/ojc/workplace2/dh_moe/results/asset_crops/5152d83cf94ffff354fd77377f0fd6d9/comparison.png)
- `22d221e510c5ecd4cee013ddd26eb720`：[comparison](/mnt/ojc/workplace2/dh_moe/results/asset_crops/22d221e510c5ecd4cee013ddd26eb720/comparison.png)
- `4523caf39e5e1fa61941df8b918397cf`：[comparison](/mnt/ojc/workplace2/dh_moe/results/asset_crops/4523caf39e5e1fa61941df8b918397cf/comparison.png)

完整结构化记录见 [visual_review.json](visual_review.json)。视觉结论应与同场景指标、资产 ROI 覆盖和单种子限制共同解释；没有填写人工胜率。
