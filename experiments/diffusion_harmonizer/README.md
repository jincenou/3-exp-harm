# NVIDIA DiffusionHarmonizer 推理

从服务器上的任意新终端执行以下两条命令。第一条运行官方时序模式，第二条运行同一权重的单帧模式。两条命令均已用私有驾驶序列验证。

```bash
/mnt/ojc/workplace2/diffusion_harmonizer/run.sh temporal
/mnt/ojc/workplace2/diffusion_harmonizer/run.sh nontemporal
```

默认输入为 `inputs/private` 的 8 张 PNG。替换输入时，把图像目录作为第二个参数传给 `run.sh`，目录仅放后缀为小写 `.png`、`.jpg` 或 `.jpeg` 的图像。时序模式按文件名升序逐帧执行，请用补零文件名保持时间顺序。每次执行都在 `outputs/` 下创建独立目录，包含输入副本、增强图像、实际历史读取记录和逐次验收结果。终端会打印目录路径。

## 已验证的执行环境

源码检出自 [NVIDIA/harmonizer 的固定提交](https://github.com/NVIDIA/harmonizer/tree/826c1998796e024bc82c9843b3ec515c50737573)。复用历史镜像 `harmonizer-cosmos-env:cuda128`，由 `container.sh` 按完整镜像 ID 启动，使用镜像内的 `/usr/bin/python`。该镜像基于 NVIDIA PyTorch 25.03，CUDA 12.8，包含 Cosmos Predict2 1.0.9。两个官方补丁已在实际导入的包路径做反向干跑核验，详见 [patches.log](logs/patches.log)。推理默认使用物理 GPU 1，容器内对应 `cuda:0`。后续八卡训练入口见[官方 README](official/README.md#2-multiple-gpu-training-command)。

`run.sh` 在官方 `src/` 中调用 `inference_pix2pix_turbo_harmonizer.main()`。运行时诊断记录每次成功解码的历史输出、实际分支和模型前向张量形状。两种模式共享随机种子、权重、图像顺序及 `--timestep 250 --resolution 1024 --use_sched`。每张输出恢复为输入尺寸。

## 验收记录

| 输入 | 模式 | 结果 |
|---|---|---|
| 仓库 examples | .pkl 非时序 | [3/3 张，1024 × 576](outputs/nontemporal_CO7UhgvW/result.json) |
| 私有驾驶序列 | .pkl 时序 | [8/8 张，512 × 288](outputs/temporal_HAosK0wx/result.json) |
| 同一私有序列 | .pkl 非时序 | [8/8 张，512 × 288](outputs/nontemporal_ux746OvC/result.json) |
| 仓库 examples/0.png | 独立 .pt TorchScript | [加载及 GPU 前向通过，1024 × 576](outputs/torchscript_ppziz09v/result.json) |

独立 `.pt` 的实际接口是一个 BF16 张量，输入与输出形状均为 `[1,3,1,576,1024]`。镜像内 TE 2.1 缺少导出时使用的旧 TorchScript 算子名。`jit.py` 在当前进程注册该名称，转调 NVIDIA 原生 RMSNorm CUDA 内核，并按文件记录保留形状常量在 CPU、模型张量在 GPU 的布局。实际前向调用该内核 81 次。[运行记录](logs/jit.log) · [NVIDIA 算子实现](https://github.com/NVIDIA/TransformerEngine/blob/e5edd6cc3d5a868bb3fe4e81088d22aab505a30d/transformer_engine/pytorch/csrc/extensions/normalization.cpp#L339-L344)

私有序列来自 human_pair 验证集。场景为 `scene-0928`，相机为 `CAM_BACK_RIGHT`，插入行人资产为 `HN0024`。原始帧号从 135 到 142。第 135–138 帧预热，第 139 帧实际读取 138、137、136、135 的增强结果，模型前向含 5 个视图。其后 3 帧均命中完整历史。[输入来源与微秒时间戳](logs/sequence.json) · [运行时逐帧证据](outputs/temporal_HAosK0wx/history.jsonl) · [第 139 帧三联图](outputs/comparison.png)

权重来自 [NVIDIA Harmonizer](https://huggingface.co/nvidia/Harmonizer) 和 [NVIDIA Cosmos Predict2](https://huggingface.co/nvidia/Cosmos-Predict2-0.6B-Text2Image)。`.pkl`、Cosmos DiT 和 tokenizer 通过本机共享文件只读挂载。`logs/weights.json` 记录每项的固定版本、字节数、SHA-256 和实际来源。历史 O1 step 3500、O2 step 2500 属于项目微调记录，旧归档注明已清理。完整的本轮记录见 [status.json](status.json)。
