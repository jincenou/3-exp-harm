**整图场景专家实验：本机运行与核验**

本文件记录 2026-12-06 启动的场景专家实验。主仓库为 `/mnt/ojc/workplace2/DriveHarm-3_main_review_20261205`，下文命令均在该目录执行。“终端执行”表示可复制命令，“预期输出，不要执行”表示验收标志。本指南使用本机已有代码、环境和权重，未做换服务器复测。

2026-12-06 本轮四阶段训练、全量原生验证/测试及公共四条件七指标已完成，主队列已正常退出。结论与主表见 [实验结论](runs/scene_20261206/reports/实验结论.md)。当前场景路由未获得稳定综合优势；UniRestorer 官方权重未取得，其整模型结果仍未验证。

**1. 实验研究什么**

冻结官方 Harmonizer，在第 4、9、14、19 个 DiT block 的 FFN 输出线性层加入 LoRA。一幅图像由冻结 DA-CLIP 特征与分类器产生一次环境选择，所有位置和四个适配层使用同一个专家。每个专家是一套独立的 rank-8 LoRA，合计 204,800 个参数；两专家合计 409,600 个参数。保持 τ=250、无历史、每图一次 DiT/去噪调用。

容量对照匹配的是 LoRA 参数量。输入路由还使用冻结的 DA-CLIP 编码器及 1,025 个逻辑回归系数/偏置参数，存在额外特征提取计算；不能把“单次去噪”解释为包含分类器后总计算量与统一 LoRA 完全一样。

| 标识 | 实际含义 | 比较用途 |
|---|---|---|
| A0 | 官方权重直接推理 | 衡量适配总收益 |
| common | 从官方权重新训练的统一 rank-8 | 各分支共同起点 |
| uniform8 | common 后继续训练统一 rank-8 | 主要机制基线 |
| uniform16 | common 扩展到 rank-16 后继续训练 | 总适配参数量对照 |
| E0 / E1 | 同一个专家银行分别固定选日间常规 / 日间雨湿专家 | 专家能力交叉矩阵 |
| known | 按已有环境标签选专家 | 分类正确时的诊断结果 |
| predicted | 只看输入图像预测类别，再选专家 | 实际可部署方法 |
| swapped | 将已有环境标签的选择交换 | 检查分工是否有实际作用 |

known 和 swapped 不参与可部署方法的最优值标粗。E0/E1 在评测中处理所有环境，不能只在各自擅长子集上评分。predicted 的完整图输出由相同模型、相同数值路径下的 E0/E1 输出选择得到；另以真实分类→切换全部层→单次前向的执行检查验证逐像素一致，见 `audit/routing_execution.json`。

**2. 数据和独立划分**

使用新版 `production_f9c0698a8bcf40db` 的既有清洗清单，来源为 `/mnt/ojc/workplace2/dh_scene/data`。原始文件保持不变；本轮清单位于 `runs/scene_20261206/data`。训练输入为 `input`，监督为同曝光实拍 `gt`；重建 `target` 不进入损失。

| 集合 | 日间常规：pair / log | 日间雨湿：pair / log | 合计 pair |
|---|---:|---:|---:|
| train | 9,761 / 11 | 2,209 / 3 | 11,970 |
| val | 2,810 / 5 | 585 / 1 | 3,395 |
| test | 2,146 / 3 | 604 / 1 | 2,750 |

夜间 277 对来自一个独立 log，单列 `night.jsonl`，不进入正式训练/验证/测试。它只用于冻结分类器的域外描述，二分类器对夜间的强制选择不能解释为夜间识别准确率。

雨湿 log `b2685a235700404581dc7354dd5b4eda` 按预先确定的 SHA 排序从原训练集移入验证集，未参考修复指标。因此旧 U 见过这部分数据，不能作为新实验起点。新 common 从官方权重训练。各集合按 log 完全隔离，重复曝光的多个 pair 使用固定曝光权重。

正式环境标签来自 `runs/scene_type_512x288_20261205/versions/environment_conditions_v1/labels.json`，使用 `environment` / `environment_index`。清单保留的旧 `condition_label`、`rain_label` 是历史字段，不用于本轮路由。标签基于元数据和既有视觉核查，不应称为独立人工标注的环境真值。

读取冻结数据与当前字节核验结果：

【终端执行】
```bash
cat runs/scene_20261206/protocol.json
cat runs/scene_20261206/audit/data_files.json
```

当前数据审计已实际核验 55,176 个输入、GT、掩码文件。清单哈希、配置哈希、类别支持数均保留在协议中；不要改原 pair 或按某组预测质量重新筛选样本。

**3. 特征分类和训练预算**

特征使用本地官方 `daclip_ViT-B-32.pt`。比较语义 512 维、退化 512 维、拼接 1,024 维；整图缩放至 224×224，不使用 GT 或资产掩码。训练 log 分组交叉验证选择正则强度，验证集按类别和 log 均衡的准确率选择表示，最后冻结分类器，再看测试集。

`routing/lock.json` 锁定拼接表示、C=0.01，验证分数为 0.9332452688124377。该数值是环境分类分数，不是修复质量收益。特征提取时 batch=32，实际在线分类 batch=1；修复评测采用每张输入实际执行的在线路由结果。

四个训练阶段分别为 common、uniform8、uniform16、bank。common 两遍数据；后三个分支从同一 common 各训练两遍。每阶段 23,940 次样本呈现、2,994 次更新，有效 batch=8，最后小 batch 不填充、不丢弃。后三组严格共用 `branch_ledger.jsonl`。专家银行总预算与统一模型相同，不是每个专家各额外领取一份完整预算。

原生训练分辨率 1024×576；BF16 主干、FP32 LoRA；AdamW lr=2e-5、betas=(0.9,0.999)、weight_decay=0.01、梯度裁剪 1。损失为 MSE + 0.3×clamp(LPIPS-VGG,0,0.3)。银行按每张训练图的环境标签只计算所选专家的数据梯度；所有参数共享全局 AdamW 时钟。没有新增频率分支、正交损失或时序模块。

零增量/关闭适配器回到基线，common→两个专家复制的输出相同。rank-16 扩展前后的 FP32 更新矩阵相同，但公共 512 BF16 路径在工程样例出现最大 6/255、平均约 0.15–0.20/255 的像素差，记录于 `audit/shared_preflight.json`；不能声称 rank-16 初始 PNG 逐像素相同。

正式 common 权重又做了单独核验：三分支的真实初始参数均与八卡首步记录一致，两个专家在四张固定验证样例上均逐像素等于 common。rank-16 的 FP32 更新矩阵仍完全相同，但这四张图的最大 BF16 输出差分别为 19、3、4、5 个灰度级，平均差为 0.137–0.196 个灰度级；详见 `audit/formal_initialization.json`。这些是改变矩阵计算形状后的实际数值差，不能写成全分支初始输出完全相同。主要分工归因仍使用起点逐像素相同的专家银行与 uniform8。

**4. 复用已有运行环境**

`run_scene.sh` 调用已安装的 `/mnt/ojc/miniconda3/envs/dh_moe`，并在固定 Cosmos Docker 镜像中运行。实际版本 Python 3.12.3、torch 2.7.0a0+7c8ec84dab.nv25.03。入口直接选择解释器，容器里的 CONDA_PREFIX/CONDA_SHLVL 为空是正常现象。评分用 `run_eval.sh --score` 与 `.venv-score`：Python 3.10.20、torch 2.7.1+cu128、torchvision 0.22.1+cu128、NumPy 1.26.4、Pillow 11.1.0；已执行 pip check，无依赖冲突。

检查环境身份，不安装或升级现有环境：

【终端执行】
```bash
pwd
which python
.venv-score/bin/python -c 'import sys,torch,torchvision,numpy,PIL; print(sys.prefix); print(torch.__version__,torchvision.__version__,numpy.__version__,PIL.__version__)'
.venv-score/bin/python -m pip --version
.venv-score/bin/python -m pip check
DH_SCENE_GPUS=0 bash run_scene.sh -c 'import sys,os,torch; print(sys.prefix); print(torch.__version__); print({k:os.environ.get(k) for k in ("CONDA_PREFIX","CONDA_SHLVL")})'
```

不要用当前 shell 的默认 Python 解释器推断训练环境。数据与权重路径已经在运行脚本和冻结配置内绑定；本机无需复制大模型或重装依赖。

**5. 查看进度和续接**

先核对真实 tmux/容器进程，再读取队列。队列 JSON 可能在异常退出后保留旧状态，不能单凭它认定任务还活着。

【终端执行】
```bash
tmux list-sessions
docker ps --format '{{.Names}} {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
cat runs/scene_20261206/queue.json
tail -n 20 runs/scene_20261206/logs/evaluation.log
```

主 tmux 为 `dh_scene_study`，评分接入预检为 `dh_scene_seven_preflight`。主队列训练完成后依次进行共同 512 推理、真实路由核验、官方 A0 七指标复测、新方法七指标、原生全量验证/测试和最终证据检查。GPU 任务由 asyncio 调度，每张卡承接独立任务。集合指标汇总全部特征后计算，不平均各卡的距离。

若主进程已退出，先检查 `logs/launcher.log`、`logs/evaluation.log` 和 `evaluation_jobs` 中失败任务的同名日志，解决明确报错后再续接。以下命令有进程锁；已完成的训练阶段不会重训，有 checkpoint 的未完成阶段按原样本顺序恢复。

【终端执行】
```bash
tmux new-session -d -s dh_scene_study -c "$PWD" '.venv-score/bin/python -u -m harmonizer_scene.launch >> runs/scene_20261206/logs/launcher.log 2>&1'
```

正式四阶段已于 2026-12-06 完成。训练核验可单独重跑：

【终端执行】
```bash
.venv-score/bin/python -m harmonizer_scene.final_audit --training-only
cat runs/scene_20261206/audit/training_complete.json
```

【预期输出，不要执行】
```text
TRAINING_ANCESTRY_AUDIT_PASSED
```

完整运行的源码哈希在 `evaluation_plan.json`；训练模型内部另保存配置、初始化、清单、已消费样本顺序和冻结主干哈希。工程测试每种模式只跑 2 步，用于梯度/八卡同步验收；正式权重均为 2,994 步，不使用工程 checkpoint 评分。

**6. 统一七指标与原生结果分别查看**

公共主表使用 scene-0018/0103/0637 的 CAM_FRONT，30k/5k×multi/none 四条件分别计算。每方法实际生成 2,780 张 512×288 PNG，每段前四帧排除后评分 2,732 张；每条件 683 帧、36 个连续十六帧片段。multi 每条件 2,053 个逐资产裁剪、1,533 个几何参考。GT 是同曝光实拍；PNG 来自真实 512 推理并按乘 255 后截断量化。

七指标完全继承 `runs/seven_metrics_512x288_20261206/evaluation/protocol.yaml`，父 SHA 为 `e2a0c43f3c7022987edb89792505d3d0150bd538af4dff8609f80ed85169bfb2`。使用原有数值核心，仅适配方法登记和输出目录。DINO 是 DINOv2 CLS 对同帧 Input 的余弦相似度；Temporal 是固定片段相邻帧像素差的一致性分数；Geometry 是固定检测器对三维车辆投影框的匹配误差。具体权重、精度和处理见父协议，不按指标名称另行定义。

2026-12-06 接入预检已完成：同一官方 A0 预测在四条件全部适用指标上与父评测的完整精度差值为 0。原始证据在 `runs/scene_20261206/seven_preflight/evaluation/reference_check.json`，日志最终标志为 `ALL_SEVEN_PREFLIGHT_PASSED`。这项结果验证评分实现，不能当成场景专家收益。

输出位于 `runs/scene_20261206/seven/evaluation`：

- `evaluation_report.md`：四条件表，主条件为 30k＋multi。
- `all_conditions_full_precision.csv`：完整精度。
- `metric_deltas.json`：分别对 uniform8 和既有 trained3000_A0 的差值。
- `reference_check.json`、`standard_recheck.json`：同一官方 A0 预测的复算误差。
- `methods.json`、`evaluation_manifest.jsonl`、`clips.jsonl`、`assets.jsonl`、`protocol.yaml`：完整协议及成员。
- 上一级 `methods/scene_方法名`：FID/I3D/DINO/资产特征、逐帧 LPIPS、检测与匹配记录。

原生 1024 全量验证/测试结果位于 `reports/native.json`，用于跨环境专家矩阵和分类错误分解。它与共同 512 主表数据、分辨率及量化不同，不能混填。原生逐帧记录全部保留，只保存预先固定的每场景/相机视觉子集以控制磁盘占用。

训练是否完成和科学结论是否成立是两件事。全量计算后运行：

【终端执行】
```bash
.venv-score/bin/python -m harmonizer_scene.final_audit
```

【预期输出，不要执行】
```text
SCENE_FULL_COMPUTATION_AUDIT_PASSED
```

科学验收要检查 predicted 相对 uniform8/uniform16 的效果、known 与 predicted 的差距、E0/E1 跨环境表现，以及固定视觉样例中的改善和退化。雨湿测试只有一个 log，不能据此声称广泛环境泛化。Temporal 也会被平滑提高；Geometry 包含检测器误差。

上述科学核对现已完成，完整诊断位于 `reports/test_specialization.json`、`reports/shared_scene_scores.json` 和三份视觉 review JSON。可从既有完整精度记录重新汇总，无需 GPU、无需重训：

【终端执行】
```bash
.venv-score/bin/python -m runs.scene_20261206.analyze_split --split val
.venv-score/bin/python -m runs.scene_20261206.analyze_split --split test
.venv-score/bin/python -m runs.scene_20261206.analyze_shared
.venv-score/bin/python -m runs.scene_20261206.write_report
```

【预期输出，不要执行】
```text
SHARED_SCENE_AGGREGATION_VERIFIED
SCIENTIFIC_REPORT_WRITTEN
```

`analyze_split.py` 的区间按 log 重采样并保留场景等权主估计量，区别于原 `native.json` 中另标的 log 等权诊断区间。单一训练 seed、四个测试 log 和唯一雨湿测试 log 不足以验证训练方差与广泛环境泛化。完整原生测试保留了 2,750 对×6 个基础模型的逐图记录；加上验证集共 36,870 条。公共新推理的 13,900 条实际事件均核验了 τ=250、无历史、一次去噪，官方 A0 复用父实验已有预测。

**7. 已遇到的问题和恢复边界**

只读数据审计曾在受限执行环境的 asyncio 线程唤醒处停住，真实进程无 CPU/I/O 推进；移到本机 tmux 后完成全部字节校验。这没有改变训练数据和数值逻辑。若再次出现同类问题，确认原审计已退出后，可在 tmux 执行：

【终端执行】
```bash
tmux new-session -d -s dh_scene_data_audit -c "$PWD" '.venv-score/bin/python -u -m harmonizer_scene.data_audit >> runs/scene_20261206/logs/data_audit_host.log 2>&1'
```

身份哈希不一致时应定位被修改的源文件或数据，不能删除协议文件绕过检查。磁盘不足时队列会明确失败；不要删除旧实验结果，先规划本轮输出空间再续接。

UniRestorer 源码已下载并记录归档哈希；作者两个公开下载入口返回登录 HTML，未取得可严格加载的权重，补查 ModelScope/Hugging Face 未找到已核实可用的替代文件。因此没有 UniRestorer 整模型结果，不能把下载命令的零退出码解释为复现成功。证据保留在 `external/status.json`，不影响本次 Harmonizer 对照。

**8. 版本与迁移记录**

主仓库基底提交 `e5f6d382c844636f3b4d1cb601c3edfdc0790085`，工作区另有此前实验和其他任务改动。实际本轮版本以冻结源码 SHA 为准。建议版本管理本轮 `harmonizer_scene/`、`run_scene.sh` 和本指南；不要把数据、权重、预测、缓存、第三方源码归档当作本轮源码提交，也不要一并提交来源未确认的既有改动。

换服务器复测清单：还原已冻结源码、同一容器镜像及两套解释器；按协议还原数据与权重身份和路径映射；核对 GPU/依赖版本；重新执行零增量、八卡同步、实际单次去噪与 A0 七指标复测；保留全部检查日志。当前运行脚本绑定本机绝对资源路径，尚未验证通用迁移入口。
