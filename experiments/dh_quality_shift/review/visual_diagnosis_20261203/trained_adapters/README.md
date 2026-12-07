# 已训练适配器的局部视觉核查

核查日期：2026-12-03 UTC。此次只读取已有输出，无新推理、训练或进程变更。AI 非盲定性观察，实际打开了两张原六列对比图及本目录两张新排版图；没有由两图估计总体发生率。

## 对照是什么

共同基础权重：`/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl`。

- B0：官方权重直接推理。
- B1：在冻结主干的四层 FFN 上训练两个 rank-4 增量，各固定权重 0.5。
- B2：同样的两路增量，用两个 sigmoid 门的均值共同调制。
- B3：同样的两路增量，分别使用各自的 sigmoid 门。

B1/B2/B3 是各自从共同初始化训练的平行对照，不是依次接着训练的三个阶段。均为 1,500 更新、有效 batch 8、seed 42，固定 timestep 250、history 0。最终适配器分别在 `dh_moe/runs/B1/final.pt`、`B2/final.pt`、`B3/final.pt`。三个 `status.json` 均记载 complete、step 1500、frozen_unchanged=true。

源码依据：`dh_moe/code/common.py`、`code/experts.py`、`code/evaluate.py`；锁定训练条件见 `dh_moe/config.json`。

## 两张实际观察

1. `01_suv.png`，scene-0345，曝光 `24234f489233ef51a80236e25d5a3471`。B0 增加车底暗部，输入悬浮感减轻。B1 至 B3 的车轮、车门、车头反差更低，B2/B3 车顶与轮周有更明显灰雾/晕边；这不只是高频纹理消失，也涉及局部对比和边界。GT 的车身投影与输入不同，这个差异在输入中已存在。B2/B3 在此图难以稳定肉眼区分。
2. `02_postal_truck.png`，scene-0637，曝光 `4523caf39e5e1fa61941df8b918397cf`。B0 整理了重建残影和车身表面；B1 至 B3 中驾驶室和车轮附近半透明残影重新更可见，轮周边界变软。车身文字在输入中已不可读，输出也未恢复；不能说由这些图证明模型新生成了错误文字。GT 的车窗、驾驶室轮廓和整车投影与渲染本身不同，GT 本身也有前景模糊遮挡。

两图都未发现足以明确认定的新增伪纹理，主要新增可见问题是柔化、灰晕和残影。两张图全图 LPIPS 与 ROI LPIPS 均从 B0 到 B3 改善，说明整体指标改善可与局部清晰度问题并存：SUV ROI LPIPS 0.478025 → 0.449485；邮政车 0.539211 → 0.519062。指标来源是 `dh_moe/runs/evaluation/test/B*/per_image.csv`，未重新计算。

## 图像来源与尺寸

六列来源为 `dh_moe/results/asset_crops/<曝光ID>/{Input,B0,B1,B2,B3,GT}.png`，分别为 522×272 和 595×361 的同位置裁剪。上排 Input/B0/GT，下排 B1/B2/B3。此处只在白底重新排版，不缩放、锐化或改色；来源文件 SHA-256 见 `sources.json`。原裁剪生成代码 `dh_moe/code/compare.py:62–72` 统一使用 1024×576 评价分辨率。

## 与其他任务区分

时间步扫描 `dh_tau/dh_quality_shift` 使用同一个冻结官方权重，不是这里的 B1–B3 新适配器。`dh_scene` 本次读取时共同 G 的状态为 training、step 20，存在工程检查权重和训练中权重，但未找到正式新方法视觉评测输出。不能把本目录观察写成 dh_scene 场景专家的已完成结果。
