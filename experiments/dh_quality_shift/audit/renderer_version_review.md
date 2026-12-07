# 渲染版本与评测入口独立审查

审查日期：2026-12-02 UTC。这里只读源码、配置和生产审计，并以 CPU 执行评测入口的区域选择函数；未调用 GPU、修改原始数据或配对清单。

## 渲染器 SHA 不同意味着什么

生产组记录有 5 种 `code_sha256`，对应组数为 2,174、529、178、17、1；5k 重放统一为 `5dbdaddb…ed01ed6`。这个字段不是单个 RGB 渲染函数的 SHA，而是 **“绝对文件路径 → 文件 SHA”字典的整体 SHA**，包含入口脚本、辅助函数，以及 nerfstudio 和 gsplat 包下的全部 Python 源文件。5k 还加入 checkpoint/capture 合同校验文件。因此，入口文件不同就会使整体身份不同，不能仅凭这个字段推断目标图采用了不同 RGB 算法。

当前可读的 `render_object_subsets` 各版本与 `render_degraded_subsets.py` 都在删除资产前调用 `model.get_camera_outputs(camera)['rgb']` 生成未编辑 target。共同的 `native.load_model` 加载原生 SplatAD RGBDecoderCNN 和 appearance embedding，使用 `eval()`；原生模型在 eval 模式下的 downscale factor 恒为 1，不会因 checkpoint.step=5000 而自动输出训练期的低分辨率图。RGB 经过同一 CNN 和配置背景分支，保存使用相同的 `clip(value*255+.5)` uint8 转换。

本次补充实测：

- 34 场景 production 与 5k 的 `config.pipeline.model` 经过安全 YAML AST 比较，全部一致。
- 每个场景生产 checkpoint SHA 和 capture SHA 均唯一，没有同场景混用多个 production checkpoint 的证据。
- 34 份 5k capture 元数据均记录原始相机配准检查通过，且其 source-reference capture SHA 与该场景全部 production 组完全一致。
- 两版配对渲染审计均保留完整传感器画面几何；逐版计 17,394 个六相机引用，尺寸与 crop 的实际汇总见 JSON。
- 冻结 plan 的 K、camera-to-world 和 asset world transform 身份已由主配对审计核对。5k capture 校验源码额外检查 camera metadata、时间、内外参、图像顺序和六相机组不变。

这些证据支持 A 使用相同定义的全分辨率原生重建图，未发现 A 分辨率或背景分支被主动替换。但当前渲染入口是未提交文件，项目 Git HEAD 停在 2026-11-03；已检查的发布审计只保存历史整体 SHA，没有完整逐文件历史清单。**尚不能把 5 个历史整体 SHA 全部恢复成逐文件冻结执行环境，也不能证明历史数值行为完全相同。** 结论应保持为两个发布重建版本的配对比较。

B 的当前源码还存在明确的工程差异：5k 固定源成员和 GT、增加 checkpoint/capture 前置核验、增加编辑支持外背景不变的断言、使用原子 PNG 保存，并可省略 removed 诊断图。当前两套入口都使用 local edit envelope、原生去资产 CNN 背景与深度排序资产合成。这些差异不能被一概表述为“只改包装、数值完全一致”。

## worker 与清单的兼容性

读取的 `worker.py` 和 `engine.py` 身份保存在 JSON。审查确认：

- A 的 `input` 绑定未编辑 target，评分 GT 仍为实拍；A 的全图指标不使用回插掩码。
- 评分前重新检查每个版本 input 和 GT 的 SHA。
- B 把两版所有 `support_masks`、edit envelope、native alpha 和可见 alpha 取并集，逐文件检查 SHA；两版使用同一背景与资产裁剪。
- `prior_semantic_exclusion` 字典完整进入结果记录，场景、log、split 和物理曝光 ID 也保留。
- CPU 区域验收从 B_visible 每场景固定取第一条，直接执行被审查的函数；检查交换版本遍历顺序后裁剪不变，并检查存在的背景框不与任一版本的源支持区域相交。具体 34 条结果见 JSON，不声称等价于全量区域数值验收。

运行和分析需保持三个约束：

1. 同 key/version 的输出路径不区分 manifest 文件名，续跑会检查 manifest SHA。因此每个实验固定 canonical manifest，以 `--split` 过滤，不能在 A_all/A_val 或 B_visible/B_all 间切换后覆盖同路径。
2. 结果没有复制 `visibility_class`、`b_visible_exposure`、`a_key`，统计时需要按 key 回连冻结 manifest，才能正确得到零可见、单侧可见和 A/B 同曝光子集。
3. `--require-selection` 在 worker 内只检查 JSON 存在且非空。真正的选步锁定还需由协调器核对候选及选择文件 SHA，并保留锁定记录；该布尔断言本身不足以证明策略符合锁定选择。

详细路径、文件 SHA、行号、34 场景配置核对和 CPU 区域检查见 [renderer_version_review.json](renderer_version_review.json)。
