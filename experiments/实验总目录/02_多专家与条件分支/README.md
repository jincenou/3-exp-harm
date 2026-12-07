# 多专家与条件分支

包含早期空间双专家、整图条件专家和后续秩级混合研究。后续研究的工程测试不计作正式训练结果。

代码按用途分类，文件均指向原始源码。数据、权重、报告也采用链接，不再复制一套。运行命令沿用各原项目的复现说明。

| 代码分组 | 原始目录 | 文件数 |
|---|---|---:|
| [空间双专家](01_代码/空间双专家/README.md) | `dh_moe/code` | 17 |
| [整图条件专家](01_代码/整图条件专家/README.md) | `dh_scene/code` | 47 |
| [秩级混合研究](01_代码/秩级混合研究/README.md) | `dh_moe_research/code` | 6 |
| [场景专家调研](01_代码/场景专家调研/README.md) | `dh_scene_research/code` | 3 |

| 资料入口 | 保存位置 |
|---|---|
| [02_数据与配置/空间专家划分及审计](02_数据与配置/空间专家划分及审计) | `dh_moe/audit` |
| [02_数据与配置/条件专家划分](02_数据与配置/条件专家划分) | `dh_scene/data` |
| [02_数据与配置/条件专家配置](02_数据与配置/条件专家配置) | `dh_scene/configs` |
| [03_权重/空间_B1_final.pt](03_权重/空间_B1_final.pt) | `dh_moe/runs/B1/final.pt` |
| [03_权重/空间_B2_final.pt](03_权重/空间_B2_final.pt) | `dh_moe/runs/B2/final.pt` |
| [03_权重/空间_B3_final.pt](03_权重/空间_B3_final.pt) | `dh_moe/runs/B3/final.pt` |
| [03_权重/条件_G_final.pt](03_权重/条件_G_final.pt) | `dh_scene/runs/G/final.pt` |
| [03_权重/条件_G_continue_final.pt](03_权重/条件_G_continue_final.pt) | `dh_scene/runs/G_continue/final.pt` |
| [03_权重/条件_E0_final.pt](03_权重/条件_E0_final.pt) | `dh_scene/runs/E0/final.pt` |
| [03_权重/条件_E1_final.pt](03_权重/条件_E1_final.pt) | `dh_scene/runs/E1/final.pt` |
| [04_结果与报告/空间专家结论.md](04_结果与报告/空间专家结论.md) | `dh_moe/results/结论.md` |
| [04_结果与报告/空间专家完整结果](04_结果与报告/空间专家完整结果) | `dh_moe/results` |
| [04_结果与报告/条件专家最终测试](04_结果与报告/条件专家最终测试) | `dh_scene/reports/analysis/test/final` |
| [04_结果与报告/条件专家FID_FVD](04_结果与报告/条件专家FID_FVD) | `dh_scene/reports/distribution` |
| [05_最终展示/空间专家精选](05_最终展示/空间专家精选) | `dh_moe/results/fixed` |
| [05_最终展示/条件专家审片](05_最终展示/条件专家审片) | `dh_scene/reports/review` |
| [06_后续研究/秩级混合调研.md](06_后续研究/秩级混合调研.md) | `dh_moe_research/调研与迁移.md` |
| [06_后续研究/场景专家协议.md](06_后续研究/场景专家协议.md) | `dh_scene_research/下一轮协议.md` |
