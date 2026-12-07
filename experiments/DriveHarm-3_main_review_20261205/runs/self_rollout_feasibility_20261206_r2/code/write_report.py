from pathlib import Path
import json,datetime
RUN=Path(__file__).resolve().parents[1]
s=json.loads((RUN/"summary_v2.json").read_text());repeat=json.loads((RUN/"repeat_comparison.json").read_text());resources=json.loads((RUN/"resource_snapshot.json").read_text())
assert len(s["cases"])==8 and all(x["status"]=="passed" and x["updates"]==2 for x in s["cases"].values())
rows=[]
for name in ["S1_512_gpu","B1_512_gpu","B2_512_gpu","S1_1024_gpu","B1_1024_cpu","B2_1024_cpu","B1_512_cpu","B2_512_cpu"]:
 x=s["cases"][name];rows.append(f"| {name} | 2/2 | {x['peak_allocated_gib']:.2f} | {x['peak_reserved_gib']:.2f} | {x['max_host_rss_gib']:.2f} | {x['mean_update_seconds_including_audit']:.2f} |")
text="""**本轮结论：已经找到能完成短程更新的两种容量方案，但没有启动正式 Self-Rollout 训练。**

512×288 保留完整五帧解码和原候选损失，B1/B2 均完成两次参数更新，峰值 GPU allocated 约 32.3 GiB。1024×576 使用 CPU 保存反向所需张量，也能完成两次完整更新；这解决了本轮样本的容量问题，数值等价性仍需单独判断。

这是用户要求“看看怎么样调整实验才不会 OOM”后的隔离工程核验。原数据、既有模型、七指标结果、原训练入口和冻结配置保持原样。正式 B1/B2 仍为未启动，没有生成正式训练 checkpoint。

**实际测试范围**

使用原 `b_experiment/configs/full_compute_candidate.json` 和 `b_model.py`，从固定 Cosmos foundation 初始化，FP32 参数、BF16 autocast、AdamW、相同数据及随机种子。B1 使用真实历史；B2 在真实九帧窗口上先生成八帧自身输出，取最后四帧作为截断梯度的历史，再监督第九帧。所有时序探测保留当前帧＋四历史、完整上游 VAE 解码和原候选损失，没有采用只解码当前帧的路径。

每项测试是单卡、microbatch=1、累积两次、两次参数更新，覆盖四个真实九帧窗口，含 5k 与 30k 条件。S1 探测仅取这些窗口的当前帧。输出、梯度、更新后参数和优化器状态均记录哈希；输入文件逐一核对原 SHA256。本轮不是正式 E32、DDP 或长时间稳定性验收，也不是已经训练出合格 S1。

| 配置 | 完成更新 | 峰值 GPU allocated / GiB | 峰值 GPU reserved / GiB | 最大单进程 CPU RSS / GiB | 每更新平均秒数* |
|---|---:|---:|---:|---:|---:|
"""+"\n".join(rows)+"""

*时间包含输出/梯度核验的部分开销，不包含全部后续参数与优化器哈希落盘，且存在并发干扰，只用于本轮工程量级参考。allocated 是 PyTorch 实际分配峰值，reserved 是缓存分配器预留峰值；均不等于整张卡所有进程的 nvidia-smi 总占用。不能由两步直接推算完整训练耗时。

第一步后优化器状态已经分配，第二步峰值明显上升。因此正式容量判断引用两步中的最大值，而非首步约 26.9 GiB 的较低数值。

**CPU 暂存是否改变结果**

`torch.autograd.graph.save_on_cpu(pin_memory=False)` 将前向保存的中间张量移到 CPU，反向需要时搬回 GPU；它不主动删帧、不改变损失、不增加前向重算。[PyTorch 2.7 接口说明](https://docs.pytorch.org/docs/2.7/autograd.html#torch.autograd.graph.save_on_cpu)

512×288 下，普通 GPU 路径和 CPU 暂存路径的初始参数、样本一致，第一次更新的两个前向输出与各项损失逐位相同；反向梯度、Adam 状态和更新后参数存在哈希差异，第二次更新的输出和损失也有差异。B1/B2 的第二步最大总损失差分别约 0.00015117 / 0.00015801。

随后在同一物理 GPU 上，用完全相同的普通 GPU 路径独立重复两次更新：它自身也不能逐位复现梯度与参数，第二步最大总损失差分别约 0.00012819 / 0.00014919。原时序损失使用 `grid_sample`；PyTorch 文档明确其 CUDA 反向可能非确定。该文档说明这是一个需排查的来源，尚未证明它是本次所有差异的唯一原因。[grid_sample 文档](https://docs.pytorch.org/docs/2.7/generated/torch.nn.functional.grid_sample.html)

因此，目前不能把差异全归因于 CPU 暂存，也不能凭两个损失差接近就认定最终训练无影响。本轮仅证实短程容量可行；没有原 1024 完整 GPU 基准可直接比较，没有完成梯度误差量级、DDP、完整训练或最终七指标等价性核验。CPU 暂存暂不进入正式训练。

**后续调整建议与八卡安排**

1. 若采用 512×288：S1、B1、B2 全部统一该分辨率，保留九帧窗口、四帧历史、完整解码、损失与参数范围。先做 DDP 与有效 batch=32 的完整更新核验；可考虑 S1 八卡，之后 B1 四卡＋B2 四卡并行，每支 microbatch=1、累积8次。该方案改变原 1024 训练条件，会影响训练结果及细节尺度，不能称为原实验的等价实现，也不能将两个分辨率成绩混作同一对照。它目前只是待确定的新训练协议候选。
2. 若坚持 1024×576：继续核验 CPU 暂存相对普通执行的数值影响，或使用能够容纳原完整计算的资源。本轮每个 1024 暂存进程约需 102 GiB 主机内存；八个同类进程约 818 GiB，超过本机约 756 GiB 物理内存，不能直接八卡各启一个。后续应先测试两卡/四卡训练与累积，其余卡用于独立推理/评测，不能为了占满卡让主机内存溢出。
3. 无论采用哪条容量路线，B1/B2 仍须共享正式纯单帧 S1。现有 model_3000 混合过有历史样本，不能直接当作该 S1。独立候选验证 scene-0194/1109 已有，但目前仅约 9.9/8.9 秒、30k 无编辑；需要明确验证范围及固定选步规则，不能冒充更长和四条件验证集。

本轮候选训练损失继承原 B 配置的当前帧 MSE＋0.3×clamped LPIPS＋时序项。用户提供 model_3000 的训练记录使用像素＋VGG 多尺度感知＋运动对齐时序损失；二者是不同训练来源，不能称作同一训练流程。公平的 Self-Rollout 因果比较应在 B1/B2 内固定同一损失和所有其他训练条件。

**磁盘与记录**

最新资源快照见 `resource_snapshot.json`。本轮早期可用磁盘一度约 6 GiB，随后外部状态变化，最新约 """+f"{resources['mnt_available_bytes']/2**30:.1f}"+""" GiB；本轮未删除用户数据。一个 FP32 模型约 2.70 GiB，Adam 两个矩约 5.38 GiB，单份含模型训练状态约 8.08 GiB，尚未计额外元数据；保留多个权重、两个分支恢复状态及原子写临时副本，需要正式启动前重新做存储预算。

第一版探测在优化器更新后，因审计代码对标量张量求哈希失败而退出，不是模型 OOM。v2 仅修正标量哈希方式，重新完成两次更新。旧失败记录完整保存在 `probes/`，有效结果在 `probes_v2/`，普通 GPU 重复对照在 `probes_gpu_repeat/`。

原四 CPU 探测控制进程退出码 143，但两个较慢的 1024 容器继续运行。最终是否完成以各自 `result.json`、`status.json` 和容器退出复核为准；不将控制进程退出视为模型失败或成功。

主要记录：`summary_v2.json`、`repeat_comparison.json`、各探测目录的 `contract.json`、`samples.json`、`updates.json`、`update*_hashes.json` 及 `logs/`。这些文件仅支持本文限定的工程结论。
"""
(RUN/"显存调整核验报告.md").write_text(text)
receipt={"updated_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"engineering_capacity_cases_completed":8,"ordinary_gpu_repetition_cases_completed":2,"optimizer_updates_per_case":2,"formal_S1_B1_B2_started":False,"1024_cpu_offload_capacity_probe_passed":True,"cpu_offload_numerical_equivalence_established":False,"512_full_compute_capacity_probe_passed":True,"512_resolution_change_formally_adopted":False,"multi_gpu_E32_validated":False,"qualified_common_S1_available":False,"validation_scope_frozen":False,"blocking_audit_reused":False}
(RUN/"STATUS.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
print(RUN/"显存调整核验报告.md")
