# 历史反馈

保留官方权重及新训练基线的历史来源、滚动反馈、重启和扰动复测。正式 Self-Rollout S1/B1/B2 尚无训练完成权重。

代码按用途分类，文件均指向原始源码。数据、权重、报告也采用链接，不再复制一套。运行命令沿用各原项目的复现说明。

| 代码分组 | 原始目录 | 文件数 |
|---|---|---:|
| [历史推理与分析](01_代码/历史推理与分析/README.md) | `dh_history_rollout/scripts` | 53 |
| [SelfRollout准备](01_代码/SelfRollout准备/README.md) | `dh_history_rollout/b_experiment/code` | 4 |
| [历史协议测试](01_代码/历史协议测试/README.md) | `dh_history_rollout/tests` | 7 |

| 资料入口 | 保存位置 |
|---|---|
| [02_数据与配置/原实验协议](02_数据与配置/原实验协议) | `dh_history_rollout/configs` |
| [02_数据与配置/新基线协议](02_数据与配置/新基线协议) | `dh_history_rollout/trained_baseline/configs` |
| [02_数据与配置/新基线曝光清单](02_数据与配置/新基线曝光清单) | `dh_history_rollout/trained_baseline/data` |
| [02_数据与配置/SelfRollout准备数据](02_数据与配置/SelfRollout准备数据) | `dh_history_rollout/b_experiment/data` |
| [03_权重/官方权重](03_权重/官方权重) | `dh_history_rollout/checkpoints/nvidia` |
| [03_权重/新基线加载与身份记录](03_权重/新基线加载与身份记录) | `dh_history_rollout/trained_baseline/audit` |
| [04_结果与报告/原实验结果.md](04_结果与报告/原实验结果.md) | `dh_history_rollout/reports/历史误差实验结果.md` |
| [04_结果与报告/原实验完整指标](04_结果与报告/原实验完整指标) | `dh_history_rollout/reports/metrics_long_v2` |
| [04_结果与报告/实例诊断.md](04_结果与报告/实例诊断.md) | `dh_history_rollout/reports/实例区域诊断结果.md` |
| [04_结果与报告/新基线复测状态.md](04_结果与报告/新基线复测状态.md) | `dh_history_rollout/trained_baseline/执行状态.md` |
| [05_最终展示/最终交互页面](05_最终展示/最终交互页面) | `dh_history_rollout/review/final_v1/page` |
| [05_最终展示/原基线Mac视频图片](05_最终展示/原基线Mac视频图片) | `dh_history_rollout/exports/presentation_white_download_v1` |
| [05_最终展示/视觉问题精选](05_最终展示/视觉问题精选) | `dh_history_rollout/exports/视觉问题_Mac离线查看_v1` |
| [06_后续任务/SelfRollout状态.md](06_后续任务/SelfRollout状态.md) | `dh_history_rollout/b_experiment/执行状态.md` |
