# 四个同曝光视觉对照

保留原规则选出的三个 A 曝光和一个 B 曝光。本轮 a=b=c=250，所有分版本策略相对统一值的收益都严格为零，原最大/最小/中位规则因此退化为样本 ID 顺序的并列选择。这四例是固定示例，不代表改善/不变/退化分组；策略差为零也不表示模型输入到输出没有变化。
三个 A 示例均来自 scene-0103，仅用于查看同曝光的时间步响应，不构成跨场景代表性样本。跨场景结论依据全量逐场景统计。
每例两行分别为 production 与 5k，共用实拍 GT、分辨率和坐标。终审时为这四个原样例补充已扫描的175和350，显示输入、175、250、350与实拍，以便查看实际时间步响应。补充仅用于展示，没有重选样本或修改开发策略。所有重跑预测的 RGB SHA 与原扫描记录严格一致。
标注 LPIPS 来自原始浮点预测评分；显示图为量化 PNG。B 资产局部对 GT 的差异不能单独等同于生成资产身份保真度。

## 1. A — fixed_example_1_policies_identical

样本 `A_005678f0c656481dbe77ed112b440b93`；分版本相对统一值的配对 LPIPS 收益 0.000000。

![同曝光全图对照](visual_cases/01_A_panel.png)

## 2. A — fixed_example_2_policies_identical

样本 `A_007c8dfa449f4cac87f229ddf557d0ba`；分版本相对统一值的配对 LPIPS 收益 0.000000。

![同曝光全图对照](visual_cases/02_A_panel.png)

## 3. A — fixed_example_3_policies_identical

样本 `A_00afaf528cf6480e933bcae153e5d7c5`；分版本相对统一值的配对 LPIPS 收益 0.000000。

![同曝光全图对照](visual_cases/03_A_panel.png)

## 4. B — fixed_example_4_policies_identical

样本 `B_00a10c5de789c93b816e1be908265011`；分版本相对统一值的配对 LPIPS 收益 0.000000。

![同曝光全图对照](visual_cases/04_B_panel.png)

共同资产上下文坐标：`[172, 295, 1024, 461]`。

![共同资产局部对照](visual_cases/04_B_asset_panel.png)

