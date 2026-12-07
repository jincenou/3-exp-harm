# 整图场景专家：最终实验归档

本轮训练、完整原生验证/测试、四条件统一七指标和视觉检查均已完成。最新结论：按日间常规／日间雨湿训练并选择专家，尚未取得相对统一 LoRA 的稳定综合优势。

## 查看结果

- [实验过程、结果与结论](reports/实验结论.md)
- [四条件七指标完整表](seven/evaluation/evaluation_report.md) · [完整精度 CSV](seven/evaluation/all_conditions_full_precision.csv) · [相对基线差值](seven/evaluation/metric_deltas.json)
- [六段白底视频](reports/videos_white/index.html) · [静态对比图](reports/visuals)
- [原生测试专家能力矩阵](reports/test_specialization.json) · [公共逐场景结果](reports/shared_scene_scores.json)
- [本机复现指南](../../场景专家运行指南.md)

## 七个实验名称

统一 rank-8 和 rank-16 各使用一套适配参数处理所有环境。专家库包含 E0、E1 两套 rank-8 参数：从共同适配起点复制，继续训练时分别接收常规、雨湿样本的数据梯度。E0、E1 的名称指训练分工，不预先保证哪位专家修复得更好。

| 评测行 | 同一张测试图如何处理 | 用途 |
|---|---|---|
| 统一 rank-8 | 所有图都用一套 rank-8 | 通用适配基线 |
| 统一 rank-16 | 所有图都用一套更大容量的 rank-16 | 与双专家匹配总 LoRA 参数量 |
| 固定常规专家 E0 | 所有图，包括雨湿图，都交给 E0 | 测 E0 的跨环境能力 |
| 固定雨湿专家 E1 | 所有图，包括常规图，都交给 E1 | 测 E1 的跨环境能力 |
| 环境标签选专家 | 已有标签是常规就选 E0，雨湿就选 E1 | 排除自动分类误差后的诊断 |
| 输入预测场景选专家 | 只看输入图判断环境，再选 E0 或 E1 | 实际自动修复方案 |
| 交换环境标签 | 常规图交给 E1，雨湿图交给 E0 | 检验按环境匹配是否有意义 |

后五行复用同一个专家库，改变选择规则，没有分别训练五套模型。一幅图只用一个专家，所有空间位置与适配层都使用同一选择；固定专家指选择固定，专家参数经过训练。

## 必须保留的复现材料

- `training/{common,uniform8,uniform16,bank}/final.pt`：共同起点及三条分支最终权重；同目录保留训练日志、配置与八卡核验记录。
- `../../harmonizer_scene/`、`protocol.json`、`evaluation_plan.json`：冻结源码、配置和身份记录。
- `data/`、`routing/`、`features/`：固定数据成员、分类器及分类特征记录。
- `shared/`、`native/`、`seven/`：最终推理结果、原始逐样本分数、七指标特征和完整评测协议。
- `audit/`、`logs/`、`jobs/`、`evaluation_jobs/`：计算完成与运行记录。
- `external/source.zip` 及获取记录：UniRestorer 官方源码归档；未取得可用官方权重，不声称完成其整模型推理。

## 清理记录

中间检查点、工程测试权重、旧黑底视频与未完成视频、重复预检缓存和外部源码解压副本已删除。[清理清单](cleanup/manifest.json)记录路径、大小和删除前哈希；最终权重、科学结果、冻结源码和白底视频另做前后身份核验。共享数据、环境及其他实验目录保留，本轮部分路径依赖它们。

报告的数据来源表述已补全为实际使用的 new 与 next50 两批，逐集合计数见 [数据来源核对](cleanup/data_sources.json)。训练成员和结果没有因此变化。
