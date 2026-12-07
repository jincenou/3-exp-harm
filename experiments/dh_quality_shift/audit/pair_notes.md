# 主实验 A/B 配对清单说明

构建入口：`../code/build_pairs.py`。来源版本和原始数据保持不变。

## 实测规模

2,906 个当前 production 源组与 2,925 个 5k 源组取交集，得到 **2,899 个源组**。production 的 7 个人体历史组没有 5k 重放；5k 另外 26 个组已被当前 production 清理，未重新纳入。

交集对应 **16,063 条配对记录、16,002 个物理曝光、34 场景、24 个 log**。

| 清单 | 行数 | 物理曝光 | train 行数 | val 行数 | test 行数 |
|---|---:|---:|---:|---:|---:|
| A_all | 16,002 | 16,002 | 11,847 | 2,028 | 2,127 |
| B_visible | 6,464 | 6,440 | 4,495 | 872 | 1,097 |
| B_zero | 9,592 | 9,556 | 7,384 | 1,162 | 1,046 |
| B_one_sided | 7 | 7 | 5 | 0 | 2 |

A 的 `versions[q].input` 实际绑定该版本的未编辑 `target`。其 GT 始终绑定实拍 `gt`。A 对同一物理曝光的重复源记录去重；全部重复记录的两版本 target 和 GT SHA 一致，没有未解决的目标冲突。

B 每个编辑变体保留一行，后续须先在 `exposure_token` 内平均，再场景内平均、场景等权。A 的 `b_visible_exposure` 和 `b_visible_keys` 指定与 B_visible 完全相同的曝光子集。

## 可见性与零可见样本

所有 32,126 个主 alpha 掩码都已逐字节核对 SHA 并解码。可见像素定义为 uint8 alpha ≥ 3，即超过 0.01。`B_visible` 要求两版均至少存在一个可见像素，7 条单侧可见记录另列。

`B_zero` 表示两版都没有超过该阈值的回插 alpha，**不能自动解释为输入完全未编辑**。其中 9,482 条的两个版本 input 都与 A 对应 target 字节相同，可以在输入哈希验证后复用 A；其余 110 条至少一个版本 input 与 target 不同。production 原 metadata.edited 与当前阈值定义不一致的 115 条记录保留了原字段，未静默改写。

全部 B_visible 的两个版本都有 edit_envelope。`versions[q].support_masks` 包含该变体所有对应组的可见 alpha、edit_envelope 和 native_actor_alpha。共同可靠背景应取两版这些支持区域的并集，并使用预定膨胀和裁剪规则；不能只使用其中一版的 alpha。

## 研究划分及旧语义筛除

按照 `dh_moe/audit/raw_{train,val,test}.jsonl` 恢复历史场景归属，共 train 26 场景/17 log、val 4 场景/3 log、test 4 场景/4 log，跨划分 log 无交集。

scene-0019 曾因资产 `72f1af73e18d4926b38e6e64d8e42903` 的 heading_reversed 问题，整组从旧清单剔除；它在 raw_train 中已有明确 train 身份，也已被看图，不能声称新未阅确认场景。现有 A 保留该场景，B 保留旧问题标签。全部 B_visible 中 610 条带 `prior_semantic_exclusion` 标签，可用于预定的语义排除敏感性结果。

`prior_dh_record_seen` 与 `prior_dh_exposure_seen` 区分旧记录和物理曝光是否已进入原 DH 清单。这些字段不能证明未进入清单的图像从未被其他任务观察。

## 身份核验范围

2899 个组的实际生产 audit 与 5k render audit 均重新哈希；两版曝光签名、资产 ID/路径、plan/motion SHA、成员集合一致。读取并核验两版源 plan 字节，确认各曝光的 K、model_camera_to_world、world_from_native 都包含在共同冻结计划中。5k 渲染源码会以 atol=1e-5 对摄像机变换和源计划作运行时检查；本轮 CPU 审计没有重新加载 GPU capture tensor。

共 219,202 个引用路径存在非空；22,346 个小型身份文件和抽样 RGB 文件重新核对 SHA，另有上述全部主 mask 的 SHA/解码检查。RGB 抽样按每个场景、每个相机选择第一个源曝光，核验两版 input/target/gt。其他 RGB 文件保留发布声明的 SHA，推理 worker 读图时必须再次核对输入和 GT 字节。

全部 34 个 5k checkpoint 的元数据都标明 step=5000、initialized_from_checkpoint=false。生产版和 5k 使用不同代码 SHA 的渲染入口，捕获缓存 SHA 也可能不同；本研究比较的是两个发布重建版本，不能据此单独声称同一优化轨迹的训练步数因果作用。

证据入口：`pair_audit.json`、`pair_groups.json`、`pair_paths.json`、`pair_masks.json`、`pair_checkpoints.json`、`scene_split_main.json`。
