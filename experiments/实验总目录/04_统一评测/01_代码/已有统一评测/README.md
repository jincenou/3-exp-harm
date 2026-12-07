# 已有统一评测

原目录：`/mnt/ojc/workplace2/dh_unified_eval/code`。分类入口使用符号链接，内容和哈希不变。

| 用途 | 文件 |
|---|---|
| 模型与推理基础 | [adapter_baseline_bridge.py](01_模型与推理基础/adapter_baseline_bridge.py) |
| 模型与推理基础 | [adapter_runtime.py](01_模型与推理基础/adapter_runtime.py) |
| 模型与推理基础 | [diagnostic_lpips.py](01_模型与推理基础/diagnostic_lpips.py) |
| 模型与推理基础 | [infer_existing_adapter.py](01_模型与推理基础/infer_existing_adapter.py) |
| 数据与划分 | [prepare_core_protocol.py](02_数据与划分/prepare_core_protocol.py) |
| 训练与任务调度 | [run_adapter_queue.py](03_训练与任务调度/run_adapter_queue.py) |
| 训练与任务调度 | [run_core_queue.py](03_训练与任务调度/run_core_queue.py) |
| 训练与任务调度 | [run_diagnostic_queue.py](03_训练与任务调度/run_diagnostic_queue.py) |
| 指标与统计 | [aggregate_core.py](04_指标与统计/aggregate_core.py) |
| 指标与统计 | [core_metrics.py](04_指标与统计/core_metrics.py) |
| 指标与统计 | [evaluate_existing_adapter.py](04_指标与统计/evaluate_existing_adapter.py) |
| 展示与交付 | [build_fixed_visual_review.py](05_展示与交付/build_fixed_visual_review.py) |
| 展示与交付 | [build_shared_report.py](05_展示与交付/build_shared_report.py) |
| 展示与交付 | [export_trained_media.py](05_展示与交付/export_trained_media.py) |
| 展示与交付 | [finalize_trained_media_mac.py](05_展示与交付/finalize_trained_media_mac.py) |
| 展示与交付 | [package_shared_results.py](05_展示与交付/package_shared_results.py) |
| 核验与工程诊断 | [verify_adapter_runtime.py](06_核验与工程诊断/verify_adapter_runtime.py) |
| 核验与工程诊断 | [verify_core_engineering.py](06_核验与工程诊断/verify_core_engineering.py) |
