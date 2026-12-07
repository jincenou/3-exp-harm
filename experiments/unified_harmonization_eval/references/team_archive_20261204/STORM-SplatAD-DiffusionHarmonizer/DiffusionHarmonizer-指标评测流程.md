# DiffusionHarmonizer 指标评测流程

这份记录对应 `STORM-SplatAD-zero-shot-scene-comparisons` 上的 DiffusionHarmonizer 官方权重 zero-shot 扫档。六档共用同一批样本、同一模型权重和 **512×288 的单步推理**。整图 FID 衡量整组结果与实拍图的特征分布距离，资产 DINO‑struct 衡量同一资产裁剪的结构距离。资产区域 FID 来自 STORM 的 `t=350` 专项对照。

包内数据为 4,229 张场景对照 JPEG，按渲染域和场景组织。指标使用的无损输入与实拍参考的归档位置见文末。[数据目录说明](STORM-SplatAD-zero-shot-scene-comparisons/README.txt)

## 1. 固定样本和实拍参考

| 渲染域 | 样本数 | 场景数 | 同视角实拍来源 | 去重后的实拍 RGB |
|---|---:|---:|---|---:|
| nuScenes / STORM | 3,032 | 98 | STORM 验证集发布的 `__gt.png`，对应 nuScenes 原始相机图像 | 1,996 |
| nuScenes / SplatAD | 1,197 | 29 | `dataset_splatad/val/gt` 中对应的 nuScenes 原始相机图像 | 955 |

- 固定 4,229 条样本记录。每条绑定样本 ID、渲染域、场景、相机、未修复合成图、同一相机同一次曝光的实拍图和资产可见遮罩。
- 未修复基线直接使用合成输入。各档预测与它逐条对应。实拍 RGB 去重数用于说明参考来源，计算指标时保留同一实拍在不同样本记录中的出现次数。
- 两个渲染域各自计算和报告指标。输入、实拍及输出使用同一个 512×288 图像网格。

[数据绑定记录](评测参考/output/three-model-storm-splatad-asset-dino-20261203/desktop_binding.tsv) · [评测协议](评测参考/output/three-model-storm-splatad-asset-dino-20261203/protocol.json)

## 2. 生成固定档输出

1. 使用 NVIDIA DiffusionHarmonizer 的官方 `diffusion_harmonizer.pkl`，以 BF16 做单帧推理，固定随机种子为 `42`。模型默认档为 `t=250`。
2. 对每张合成输入先做 VAE 编码，再用相同输入潜变量评估 `150 / 200 / 250 / 300 / 350 / 400`。实现将档位写成 `σ = t / 1000`。每张图每档一次去噪，前向钩子核对 DiT 调用次数和传入的 `σ`。
3. 解码后的 RGB 输出保存为 512×288 无损 PNG，按样本 ID 对齐到输入和实拍。原五档的输出与特征进入归档，`t=350` 补跑沿用相同输入、编码过程和权重，DiffusionHarmonizer 共补 4,229 次前向。

[单步推理实现](评测参考/tmp/three-model-storm-splatad-zeroshot-timestep-20261203/sweep_full.py) · [t=350 补跑实现](评测参考/output/three-model-storm-splatad-t350-20261203/infer_t350.py) · [权重与特征校验记录](评测参考/output/three-model-storm-splatad-t350-20261203/feature_receipt.json)

## 3. 冻结资产裁剪

1. 在原始尺寸的可见遮罩上取像素值 `≥128` 的外接矩形。全样本中有 4 条记录的原始遮罩在该阈值下为空，使用各自已归档的可见遮罩。
2. 以矩形自身宽、高为基准，向四边各扩 15% 上下文，并裁到原图边界。
3. 将原图矩形的横纵坐标分别按对应轴比例投影到 512×288，左上向下取整，右下向上取整。将每个样本的裁剪框冻结。
4. 对未修复输入、所有档位的输出以及同视角实拍应用同一裁剪框。资产区域 FID 与资产 DINO‑struct 共享这个裁剪范围。

[裁剪生成实现](评测参考/output/three-model-storm-splatad-asset-dino-20261203/prepare_crops.py) · [遮罩和裁剪校验](评测参考/output/three-model-storm-splatad-asset-dino-20261203/verification.json)

## 4. 计算指标

### FID

1. 整图 FID 输入完整 RGB 帧。资产区域 FID 输入第 3 节冻结框内的 RGB 裁剪。
2. 像素转为浮点并缩放到 `[0,1]`，采用双线性插值到 `299×299`，设 `align_corners=False`，再映射到 `[-1,1]`。不同尺寸的资产裁剪先各自插值，再送入同一特征提取器。
3. 使用冻结的 Inception‑v3 权重 `weights-inception-2015-12-05-6726825d.pth`，取 2,048 维 `pool3` 特征。
4. 每个渲染域、每个档位各组成一套输出特征，与该域同一批实拍特征比较。用两套特征各自的均值和样本协方差计算 Fréchet 距离。未修复输入也走同一个流程。FID 越低，表示这组输出的特征分布越接近实拍。

[Inception 特征调用](评测参考/output/three-model-storm-splatad-asset-dino-20261203/asset_sweep.py) · [FID 计算实现](评测参考/output/three-model-storm-splatad-scene-fid-20261203/scene_bootstrap.py) · [FID 原文](https://arxiv.org/abs/1706.08500)

### 资产 DINO‑struct

1. 用相同资产框裁剪。等比例缩放，短边目标 224 像素，长边上限 640 像素。用 ImageNet 均值和标准差归一化。
2. 用冻结的 DINO ViT‑B/8 提取最后一层注意力的 `key`，即从 0 开始编号的第 11 层。对同一裁剪的 token 两两计算 key 的余弦相似度，得到结构自相似矩阵。
3. 对每张输出，计算它与参考图的两张自相似矩阵之间的均方差。分别使用两种参考图，并在各渲染域内对逐图距离取平均。

   - `camera_gt` 使用同视角实拍，读作输出与实拍的资产结构距离。它的未修复基线是合成输入与实拍的距离。
   - `composite_input` 使用未修复合成输入，读作输出相对原合成图的资产结构变化。基线为输入对自身，距离为 0。

DINO‑struct 越低，表示裁剪的结构越接近所选参考。批量提取实现用发布版的单图结构图做数值核对。

[DINO‑struct 实现](评测参考/output/three-model-storm-splatad-asset-dino-20261203/asset_sweep.py) · [DiffusionHarmonizer 评测定义](https://arxiv.org/html/2602.24096v2#S4)

## 5. 计算最低档占比和差值区间

1. 在每个渲染域内部按场景做 1,000 次有放回重采样。STORM 每次抽 98 个场景，SplatAD 每次抽 29 个场景。抽到一个场景就保留它的全部样本，场景抽中多次则对应样本按次数计入。六档、未修复基线及实拍共享每一次抽样。随机种子为 `20261203`，按渲染域派生序列。
2. 每次用重采样后的两组特征重算集合 FID。DINO‑struct 用被抽中的全部图像距离取平均，因此是按帧加权的。
3. 对每次重采样，在六个固定候选档中取分数最低的一档，累计频率即表中的最低档占比。分数差在 `1e-10` 内的并列档平分本次计数。
4. 用候选档分数减去 `t=250` 或未修复输入分数得到配对差值。在 1,000 个配对差值上取第 2.5 和第 97.5 百分位，得到 95% 区间。两种指标都越低越好，Δ 为负表示候选档分数降低。

加跑 `t=350` 时复用了原五档的分数与同一组场景抽样，并按新增后的六档重新统计最低档占比。

[场景重采样实现](评测参考/output/three-model-storm-splatad-scene-fid-20261203/scene_bootstrap.py) · [六档汇总实现](评测参考/output/three-model-storm-splatad-t350-20261203/score_t350.py) · [特征与场景抽样校验记录](评测参考/output/three-model-storm-splatad-t350-20261203/analysis_receipt.json)

## 6. STORM 资产区域 FID 与框内外对照

在 STORM 的 3,032 张、98 个场景上，取已保存的 DiffusionHarmonizer `t=350` 输出。用同一个冻结资产框分别裁剪未修复图、修复图和实拍图，使用第 4 节同一套 Inception 权重和预处理计算资产区域 FID。

为定位整图 FID 的变化，再将修复像素分别拼回框内或框外。两种拼接使用互补权重，框缘向内最多做 4 像素羽化。所有整图条件仍与同一批实拍原图比较。以下为该专项对照的点估计。

| 条件 | 整图 FID ↓ | 资产区域 FID ↓ |
|---|---:|---:|
| 未修复输入 | 25.03 | 56.37 |
| t=350 整图修复 | 27.31 | 49.39 |

只拼回框内时整图 FID 为 `25.34`，只拼回框外时为 `26.43`。在 `t=350` 的这个对照中，框外改动对应更大的整图 FID 升幅，资产裁剪上的 FID 同时下降。

[区域对照实现](评测参考/tmp/storm-t350-fid-region-diagnostic-20261203/diagnose.py) · [区域对照结果](评测参考/output/three-model-storm-splatad-t350-20261203/STORM-REGION-DIAGNOSTIC.json)

## 7. 复算核对值

以下为同一轮 DiffusionHarmonizer 的 `t=350` 结果，便于核对引用的渲染域、基线和参考类型。

| 渲染域 | 整图 FID 未修复 → t=350 ↓ | 资产 DINO‑struct 对实拍 未修复 → t=350 ↓ | 资产 DINO‑struct 对合成输入 t=350 |
|---|---:|---:|---:|
| STORM | 25.03 → 27.31 | 0.046502 → 0.044626 | 0.013651 |
| SplatAD | 56.48 → 39.83 | 0.041027 → 0.038723 | 0.013541 |

六档点估计、两种 DINO‑struct 参考、最低档占比和配对区间保存在完整结果中。服务器归档中的 `selection.jsonl` 和 `asset_crops.jsonl` 分别记录样本绑定和冻结裁剪框。

[完整六档结果](评测参考/output/three-model-storm-splatad-t350-20261203/RESULTS.json) · [服务器归档路径和文件校验值](评测参考/output/three-model-storm-splatad-t350-20261203/t350_common.py)
