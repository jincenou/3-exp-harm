# 时间步重评任务调研

本资料整理“使用我们的数据和官方权重，按组员协议重做 512×288 六档评测”的数据、源码、依赖、统计与实施边界。当前完成调研；依赖补齐和数值核对留待用户后续补充，新推理尚未启动。[用户要求；本轮执行记录]

2026-12-05 的本机资源核查和后续实施安排见 [详细任务陈述](../DiffusionHarmonizer官方权重时间步重评任务陈述_20261205.md)。该文按用户最新要求以我们的服务器为准，包含数据访问、权重哈希、GPU/环境、五阶段工作、统计定义和验收标准；下列 2026-12-04 审计保留其时点记录。

| 顺序 | 文档 | 读完能确定什么 | 篇幅 |
| --- | --- | --- | --- |
| 1 | [时间步重评任务详解](时间步重评任务详解.md) | 数据如何接入、哪些实现要补、如何验收整个实验 | 长，按节查阅 |
| 2 | [本轮审计 JSON](../audit/team_tau_task_survey_20261204.json) | 数量、划分、来源哈希、样例和环境检查的实际证据 | 机器可读 |
| 3 | [审计脚本](../code/survey_team_tau_task.py) | 如何复查清单关系与当前资源 | Python |
| 4 | [Next50 掩码审计](../audit/next50_team_mask128_feasibility_20261204.json)及[逐记录明细](../audit/next50_team_mask128_records_20261204.jsonl) | ≥128 阈值的有效成员与旧可见标记有什么差异 | 机器可读 |

赶时间只读详解 §1、§10、§12：分别给出任务范围、后续补交清单和执行验收顺序。准备代码时另读 §4–8；准备统计时读 §9、§11。

来源标记统一如下：

| 标记 | 含义 |
| --- | --- |
| `[用户要求]` | 当前用户的任务与阶段安排 |
| `[源码 文件:行]` | 本轮实际阅读的实现，按下表展开路径 |
| `[实测 S/N]` | 2026-12-04 当前会话的任务审计/Next50 掩码审计；完整来源在 JSON 内 |
| `[元数据 文件]` | 既有 JSON、清单或记录；不等于本轮重跑实验 |
| `[纪要]` | 交接文档或组员说明中的约定 |
| `[方案]` | 拟议实现，尚未冻结或执行 |
| `[估算]` | 明示计算过程的容量推算 |
| `[通用]` | 通用技术定义 |

本次调查以本地资料为依据，没有重新阅读论文原文，也没有执行组员模型/指标代码。图像抽样验证、清单计数及 Next50 原 mask 全量审计属于数据调查，不构成指标数值一致性验收。

| 缩写 | 绝对路径或相对展开 |
| --- | --- |
| W | `/mnt/ojc/workplace2` |
| U | `W/unified_harmonization_eval` |
| Q | `W/dh_quality_shift` |
| SC | `W/dh_scene_tau` |
| TEAM | `W/STORM-SplatAD-DiffusionHarmonizer` |
| S0 | `TEAM/评测参考/tmp/three-model-storm-splatad-zeroshot-timestep-20261203` |
| A0 | `TEAM/评测参考/output/three-model-storm-splatad-asset-dino-20261203` |
| F0 | `TEAM/评测参考/output/three-model-storm-splatad-scene-fid-20261203` |
| T | `TEAM/评测参考/output/three-model-storm-splatad-t350-20261203` |
| D0 | `TEAM/评测参考/tmp/storm-t350-fid-region-diagnostic-20261203` |
| S | `U/audit/team_tau_task_survey_20261204.json` |
| N | `U/audit/next50_team_mask128_feasibility_20261204.json` |

本资料补充 [交接文档](../新对话交接_时间步实验按组员协议重评_20261204.md) 与 [三条实验总任务](../三条实验统一与新基线评测任务_20261204.md)。交接和详解已同步用户于 2026-12-04 确认的 zero-shot 官方冻结权重、验证集选步/测试集复核及各自测试集标注约定；文档更新另登记当前哈希，历史调查快照保留其采集时内容。新两阶段权重基准仍是单独任务。

如需复查本轮调查，可在可访问上述路径、已有 Python 3.11+ 和 Pillow 的环境运行：

```bash
python3 /mnt/ojc/workplace2/unified_harmonization_eval/code/survey_team_tau_task.py
```

脚本只写 `U/audit/team_tau_task_survey_20261204.json`，会更新这份调查快照；不写旧清单、原图、模型或实验结果，不安装依赖或调用模型。预期看到 `research_only_no_inference_no_metric_parity`、292,200 条候选计数及 `A_on_B.binding_issues=[]`。驱动可见性与空闲空间随执行环境变化；需查看相应字段，不把历史快照当作启动时状态。

Next50 原 mask 检查在同一 Python/Pillow 环境下运行；[脚本](../code/audit_next50_team_mask.py)读取原图与掩码，仅写独立的审计 JSON/JSONL，不修改原清单，也不冻结正式裁剪：

```bash
python3 /mnt/ojc/workplace2/unified_harmonization_eval/code/audit_next50_team_mask.py
```

预期为 3,768 条全部检查通过，其中 1,383 条在 ≥128 下非空、4 条从旧 >0 可见集合中退出资产候选。完整数值与逐记录身份以 N 及其绑定明细为准。
