# Next50 与长序列审计

完成时间：2026-12-02T14:38:08.701640+00:00。原始数据只读；本脚本未执行模型或训练。

## Next50

- 固定版本：`/mnt/ojc/workplace2/dataset/next50/versions/production_105302f8eeb46efd`。
- 3768 条编辑配置记录，3750 个真实曝光，17 个场景、8 个 log。
- 与首批 34 场景没有曝光交集，但 7 个 log 重叠。仅 scene-0041、scene-0043 所在的 1 个 log 独立。
- 扫描角色固定为 `input→gt`。研究 split 记为 external，原发布 train/val 保存在 release_split；不据此训练或选步。
- 原元数据 edited=1406，实测 alpha 非零为1387条；19条编辑标记对应全零alpha。保留原标记，但可见编辑分层使用实测掩码。
- 物理曝光内先平均编辑变体。全 17 场景逐场景诊断与 2 场景／1 log 独立子集需分别报告。
- 官方场景描述和地点保存在 external_summary.json；没有天气标签时不凭描述推断天气。

## 长序列

- 固定版本：`/mnt/ojc/workplace2/dataset/long_sequence_demos/versions/v1`。
- 930 个真实曝光，4 条序列，3720 条来源条件记录；构建为 1860 行曝光×none/multi，每行含 5k、30k 两版本。
- train 235 曝光；test 695 曝光。其中 254 测试曝光与旧 DH test 重叠，属于既有场景连续扩展。
- 187 个 multi 零活动对象曝光保留身份；另有 scene-0637 frame143 的1帧存在活动对象但两版本alpha均全零。实际可见编辑742曝光、零可见188曝光。两版本可见性完全一致。
- 逐帧核对两版本 GT SHA、活动资产、资产绑定、世界位姿、时间戳和相机元数据。
- history=0，使用外部开发数据已经锁定的 tau；1081 仅作开发或案例。

## 核验

全部 22465 个引用输入／GT／掩码路径实测 SHA256 与来源清单一致。全部引用掩码解码检查可见性。RGB 仅做文件哈希，不声称本次全量解码。详细证据见 external_audit.json，简表见 external_summary.json。

复算命令（在 dh_quality_shift 根目录）：`python code/build_external.py`。
