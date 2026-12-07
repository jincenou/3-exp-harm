# 交付要求与证据清单

审查日期：2026-12-02。运行状态快照为 **14:35 UTC**，后续作业可能继续产生结果。本清单对照[任务书](/mnt/tmp/DiffusionHarmonizer历史误差与Self-Rollout实验任务书_20261202.md)、[冻结协议](../configs/protocol_v1.json)、推理/评价/汇总代码及实际文件；不以代码存在替代实验完成，也不以 test 效果决定 B。

**当前可以验收短 val 的推理完整性与指标覆盖；正式长序列 A 仍在执行，不能宣布整个 A 完成。** B 是满足证据与初始化条件后才实施的分支，不把“尚未启动 B”直接记为漏做训练。当前仍须写“Self-Rollout 收益尚未验证”。

## 1. 数据与运行规模

| 范围 | 已冻结数据 | 运行/产物快照 | 结论范围 |
| --- | --- | --- | --- |
| 研究 val | 3 场景、3 log；18/28/17 个真实连续曝光；5k/30k × none/multi，共12条件、252行 | 96个分支全部完成，共1,652张模型输出；12个评价分片全部完成；1,904条quality、1,796条temporal、816条diagnostic记录 | 约1.45/2.25/1.30秒的短时诊断；没有长 val |
| 独立 test | scene-0018/0103/0637；3场景、3log；695物理曝光，2,780条件行 | 包含在正在执行的正式长序列队列中，尚未完成 | 协议冻结后的最终确认；不参与训练门槛或参数选择 |
| 训练域展示 | scene-1081；1场景、1log；235曝光，940条件行 | 同上 | 单独报告，不能合并进test独立样本数 |
| 正式长序列合计 | 16条件、3,720行 | 计划 A0–A3 各3,720张，共14,880张；restart 1,868张，clean/sham/perturb各768张，总19,052次前向。快照时仅A0 1,840张、A1 943张，8个分支完成 | 仍在运行；此处数量是完整性状态，不是质量结果 |

短 val 的276个指标JSONL均有收据，本次重验全部收据SHA，无未提交文件或SHA不符。[val推理验收](../audit/val_inference_verification.json)另验证了全部1,652个输出SHA、344次clean/sham与A3等价检查、前四帧组间相同及A2使用input历史。主队列状态应查[runs/A_pipeline_queue_v1.json](../runs/A_pipeline_queue_v1.json)；其他早期queue文件保留pending模板，不能据此误判主作业未启动。

## 2. 逐项要求与证据

| 任务要求 | 对应证据 | 当前状态与还需核验 |
| --- | --- | --- |
| 模型、官方代码身份与论文/实现差异 | [model_identity.json](../audit/model_identity.json)、任务书第2节、[训练前方案](训练前方案_过程与预算.md) | 官方commit与5.04GB时序pkl SHA有记录；A使用同一pkl。最终报告须保留“公开实现不等于完整论文训练配方”，不得由A1/A3差异反推发布权重训练史 |
| 冻结模型与VAE、固定τ=250/BF16/1024×576/一次DiT | [协议](../configs/protocol_v1.json)、[VAE独立探针](../audit/vae_freeze_verification.json)、各分支runtime/逐帧journal | 通过独立探针与val运行核验。普通模型参数遍历遗漏内层VAE的问题已有单独检查；长运行结束仍应核对全部逐帧一次DiT记录 |
| 读取验收数据，不重新生产 | [long_v1审计](../audit/data_long_v1_audit.json)、[val诊断接入](../audit/data_val_diagnostic_audit.json) | 长v1全文件SHA/PNG解码、真实next链、阶段GT一致与split已审计；val采用当前质量剔除后固定清单。无长val是明确覆盖缺口 |
| 同一时序权重A0/A1/A2/A3，仅改历史 | [history_protocol.py](../scripts/history_protocol.py)、[run_inference.py](../scripts/run_inference.py)、各branch/run.json和predictions.jsonl | A0 V1；A1前四GT；A2前四当前条件input；A3本分支PNG输出。val完整，长序列待完成；不允许用旧LANCZOS单帧分数替代本次A0 |
| 启动、顺序、量化、恢复及自然事件不断历史 | history_paths及run_branch；冻结协议的四帧burn-in、BILINEAR、RGB8 PNG、BICUBIC回原尺寸 | 最近历史在前；前四V1；保存读回；journal SHA及run身份约束恢复。进入/退出/遮挡/零插入未作为reset条件。完成后应按正式manifest验完整位置及历史引用，不以目录PNG数代替 |
| PSNR、SSIM、LPIPS、input基线及区域结果 | [evaluate.py](../scripts/evaluate.py)、[metric_utils.py](../scripts/metric_utils.py)、quality JSONL与quality_by_scene_region_phase.csv | val已齐；长序列待齐。标准全图LPIPS与区域lpips_spatial分开；完美PSNR以infinite标志记录，有限值汇总不将其变为0 |
| 前四帧单列、前/中/后、同帧配对差值 | frame_metadata、paired_quality、paired_per_frame.csv | 第五帧起按等帧数三段；A3−A0/A1/A2和A3−restart均按同曝光配对。restart前四V1排除出反馈长度主比较；有效秒数与双方反馈次数保留 |
| 秒数/反馈长度曲线，同时显示输入难度和事件 | [report_metrics.py](../scripts/report_metrics.py)；metrics_val_v1与后续v2目录 | v1只绘LPIPS类曲线；本次仅补汇总代码，新增PSNR/SSIM/TWE/GT residual/有效比例曲线，与对象事件共享横轴，指标定义未改。v2正式汇总待完成验证，v1保留追溯 |
| TWE共享GT运动、遮挡/有效区、GT warp residual | FlowCache、fb_mask、temporal_metrics、cache/gt_flow_*及temporal JSONL | 代码使用同一对GT、同一冻结RAFT双向流和前后向一致性mask；各方法按有效像素归一化；输出有效比例、GT残差与预测残差增量。val已齐；长序列完成后核对每个同曝光pair的flow_cache_token跨方法/条件一致 |
| 静态背景、动态原对象、插入对象、边界 | Sources.regions及协议metric_protocol.regions | 静态背景与真实动态原对象语义mask缺失，明确N/A；native_actor是高斯归属代理；outside_edit_actor_proxy不是纯静态背景。共同区域取两阶段multi支持并集。此项是数据语义缺口，不能用1−alpha伪补 |
| 逐instance颜色、纹理、轮廓/事件诊断 | [实例定义](实例诊断定义与字段.md)、[analyze_instances.py](../scripts/analyze_instances.py)、configs/instance_analysis_v1.json | CPU实现及合成测试存在，正式instances_v1尚无完成产物。边界/Sobel是代理，不能写成GT轮廓定位精度；资产与GT外观未必同一，不把GT误差改善等同身份改善 |
| 相同当前帧、不同反馈长度的重启 | 预登记restart_fraction=0.5；restart分支与A3配对 | val128帧restart已完成；从较晚位置重新执行四帧V1，不用GT播种。长序列仍待运行及配对报告 |
| 固定局部扰动与零幅度sham | perturb_fraction=1/3、lag=1、中心40%–60%矩形、RGB各+8/255；perturbation.json | val三个独立场景已执行，clean/sham与A3逐像素相同；长序列待完成。后续不得按结果挑幅度、场景或时刻 |
| 传播须超出原图退出四帧缓存，并区分质量下降 | diagnose_group、diagnostic_summary、diagnostic JSONL/CSV/perturbation.png | lag=1时首次不再含原受扰图为fork+4，公式正确；val随访12/19/12帧，均有退出后的记录。输出差异、GT误差增量、区域内外影响、观察期内恢复阈值分别记录；是否衰减/持续/增长需要结果解释，非代码自动结论 |
| 场景/log独立、聚类不确定性 | paired_log_statistics、paired_log_bootstrap.csv | 先算每log内部配对均值，再等权汇总/重采样log；没有帧级bootstrap。仅3个val/test log，区间只作描述。此次补每指标有效log数，详见第3节 |
| FVD是否可用 | 协议、evaluate收据、summary.json | N/A：仅3个独立test场景/log，无法支持可靠分布排名。不能复制窗口“增加样本数”；无需为了完成交付强行计算FVD |
| 方法对比视频与真实时序播放 | [make_videos.py](../scripts/make_videos.py)、[make_diagnostic_videos.py](../scripts/make_diagnostic_videos.py)、videos/*/receipt.json | val已有12个六宫格+12个扰动视频。收据含完整解码帧数/PTS验证；最大PTS偏差约8微秒。视频末尾额外1ms重复帧是编码结束标记，不是新曝光。长序列视频仍待相应分支完成 |
| 分别回答历史作用/传播/长期恶化与B决定 | 最终科学结果报告与独立val gate说明 | 尚待统一结论。指标覆盖通过不等于证实退化；短val不能冒充长期证据；test只用于锁定方案的最终确认 |

## 3. 汇总脚本复核与本次最小修复

原始统计已经以log作为独立单位，但 `independent_logs` 只统计有配对记录的log，区域指标全为空时仍可能显示3。现保留这一总覆盖字段并解释其口径，同时对每个指标增加 `*_independent_logs`、`*_paired_frames`、`*_inference_status`。有效log为0时均值/区间N/A；为1时仅描述均值，不给bootstrap区间；3个log按等权log均值作描述性bootstrap。不同camera、窗口、阶段与帧均不增加独立样本数。

有效mask缺失或区域为空时，指标保持空值，不以0参与均值或配对。若区域确实存在但光流有效像素为0，其“有效比例=0”是可报告的覆盖事实，TWE仍为N/A。真正的零误差继续作为有效值。帧数仅表示覆盖，不是统计样本量。场景内绝对指标表按sequence/scene/log分组；最终跨场景文字总结也应遵守log口径，不能另用全帧池均值冒充独立均值。

新增曲线每条件9张：LPIPS/PSNR/SSIM各自的绝对值与同帧差值，分别以秒和A3反馈次数为横轴；TWE、残差变化、共享GT warp residual、有效比例的秒数/反馈曲线；另保留扰动图。方法颜色固定，PSNR单位为dB，SSIM/LPIPS为无量纲，TWE/残差为[0,1]RGB L1；差值轴明确正值表示改善还是变差；事件与各指标共用横轴。

只修改了汇总脚本与相应测试，没有修改evaluate、metric_utils、推理或冻结protocol。v2应写新目录，不能覆盖v1。验证证据：

- [test_report_metrics.py](../tests/test_report_metrics.py)：3项CPU合成测试全部通过，覆盖有效log数0/1/3、log等权而非帧等权、真零值/缺失mask区分、配对与区域汇总。
- 复用现有CPU合成集成数据，仅运行报告阶段；[report_v2_review/summary.json](../cache/synthetic_metric_integration/report_v2_review/summary.json)验证quality112、temporal103、diagnostic40条完整，9张图全部生成，空区域有效log数为0、有效全图为1。
- 已实际查看新增时序图，单位、图例及共享横轴正常。这些是合成测试，不是模型效果证据。

## 4. 当前缺口与最终验收动作

1. **等待正式长序列作业完成。** 核对19,052次计划前向、全部预定分支输出与SHA、clean/sham一致、前四帧一致及真实历史引用，再汇总长test与训练域展示；运行中的数目不作为最终分母。
2. **验收v2报告。** 所有计划条件的quality/temporal/diagnostic覆盖均齐全，汇总summary无missing/等价性失败；新增曲线与每指标有效log数存在。最终图表将train和test分别列出。
3. **补正式逐instance产物及长序列视频。** 不用合成测试或原始数据demo代替修复结果交付；核对实例记录的零可见N/A、事件窗口与视频PTS/帧身份。
4. **给出科学结论与val gate说明。** “历史使输出不同”“扰动经过反馈传播”“持续反馈导致GT质量恶化”分别回答；单看A1优于A3不能推出累积。当前没有长val，长期外推须受限。
5. **保留真正的数据语义缺口。** 静态/动态真实语义mask缺失仍为N/A；若没有补充数据，结论限于全图、渲染支持及代理区域，不能在最终报告中改名成纯背景。

## 5. B的条件式验收

[初始化审计](../audit/B_initialization_audit.json)在已检查路径内尚未确认合格的共同单帧可训练checkpoint；官方时序pkl不合格，V=1 TorchScript导出的来源、训练结构恢复和输出等价性尚未验收。该审计是明确搜索范围内的结论，不宣称服务器绝无其他文件。

B只有在**独立val上可复核的历史相关性能退化及重启/扰动支持**、**排除实现混淆**、**共同单帧初始化通过**后才能进入；用户要求训练前先说明过程与数据选择。[训练前方案](训练前方案_过程与预算.md)和[训练数据选择报告](训练数据集选择调研.md)提供该说明，主池W9文件完整性已验收，但最终池、采样表和资源探测仍待冻结。

若val证据不足或初始化未通过，可按任务书完成A并明确不进入B；这不是“欠做两组训练”。若需要新增共同单帧阶段，应单独提出仅训练一次再分叉的成本与范围，不默默改用时序权重或启动两套第一阶段。test结果不能打开上述门槛。未实际训练及评价前，不报告Self-Rollout收益、单帧损失或训练成本的实测数字。

补记（2026-12-02T14:42:06.058082+00:00）：正式短val的[metrics_val_v2/summary.json](metrics_val_v2/summary.json)已生成并通过完整覆盖检查，1,904/1,796/816条quality/temporal/diagnostic记录与v1一致；108张曲线全部存在。全图LPIPS每项有效log数为3，缺失静态背景区域为0且均值为空。本清单中正式长序列、实例及最终科学总结的待验收项仍不因此自动通过。独立B门槛结论见[B门槛独立复核](B门槛独立复核.md)。

<!-- LONG_VERIFICATION_STATUS_BEGIN -->
## 正式长序列推理与指标最终独立验收

时间：2026-12-03T02:00:40.084465+00:00。[验收记录](../audit/long_completion_verification.json)状态为 **passed**。全部 19,052 次预定前向、128 个分支的真实位置、输出SHA、RGB8 PNG头、四历史路径/来源/顺序、相同曝光随机种子、restart独立启动、自然事件不断历史及一次DiT均已核验。clean/sham与A3共 1,536 次输出SHA相同；前四帧组间共 192 次SHA核对相同。

全部 368 个指标文件收据与SHA核验通过；实际记录数为 {'quality': 22772, 'temporal': 22628, 'diagnostics': 4940}；926 对真实相邻曝光的GT光流缓存，在各方法、5k/30k及编辑条件间一致，且GT残差/有效像素记录一致。train域展示与test身份分别核对。此验收不使用test质量打开B，也不替代长序列v2曲线、视频、逐实例产物及科学结论的各自验收。
<!-- LONG_VERIFICATION_STATUS_END -->
