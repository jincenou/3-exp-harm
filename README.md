# 三条和谐化实验：代码与数值结果

保存时间步、多专家/条件分支、历史反馈和统一七指标的代码、配置、最终报告与原始数值结果。按用户要求，不保存大批预测图片、视频、训练中间输出或数据集副本。

当前正在整理；上传与恢复核验尚未完成。旧报告中的本机路径、预测图片存在性和阶段状态是历史记录，不代表归档内包含这些二进制资源。

## 主要结果入口

- 时间步：`experiments/DriveHarm-3_main_review_20261205/runs/tau_512x288_20261205/reports/`
- 多专家：`experiments/DriveHarm-3_main_review_20261205/runs/rank_20261205/reports/`
- 条件分支：`experiments/DriveHarm-3_main_review_20261205/runs/scene_20261206/reports/`
- 历史反馈原协议：`experiments/dh_history_rollout/reports/`
- 统一七指标：`experiments/DriveHarm-3_main_review_20261205/runs/seven_metrics_512x288_20261206/evaluation/`

512 和 1024 协议分开；A0/A3 是同权重的历史输入对照。Self-Rollout 的工程验证不是正式 B1/B2 训练结果。

## 目录与恢复

`experiments/` 保留原项目相对层次。依赖数据与权重需另外准备；代码和数值归档不能替代原始数据或模型权重。最终文件校验清单为 `ARCHIVE_FILES.jsonl`。已获授权删除的预测记录见 `DELETED_OUTPUTS.jsonl`。
