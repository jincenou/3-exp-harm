# FID 追加数据契约

v2 保留 v1 的全部原始 `data_index.js` 和媒体；仅新加 `data_fid.js`，在 `viewer.js` 之前以 classic script 装载，执行 `window.__VIZ_DATA__.fid = {...}`。未完成真实结果时 `status="awaiting_results"`，整个 FID 数值区隐藏；交付必须 complete。

完成态字段：

| 字段 | 类型 / 语义 |
|---|---|
| status | `complete` |
| protocolLabel | 完整短名，包含实现/模式/2048维，不把独立补测称论文严格复现 |
| featureDims | 2048 |
| scope | `pooled` |
| coverage | `{val:1705,test:1635}`，按固定manifest，保留重复GT权重 |
| selection | `{tau:number,criterion:"val_pooled_fid",locked:true}`，必须由val选出并有真实选择记录 |
| curves | `[{split:"val"或"test",tau:number,fid:number}]`，14条完整候选，原精度 |
| policies | `[{key,label,tau:number或null,fid:number,lpips:number或null,psnr:number或null,ssim:number或null}]`，test同1635帧；建议input/default_250/fid_val_global/lpips_oracle_collection；后3项均是主协议场景等权值 |
| caveats | 字符串数组；固定样本/相邻依赖及实现区别 |
| sourceFiles | 相对上游源路径与SHA记录，不作为外部浏览器媒体 |

FID是全图集合pooled统计，不能分解逐帧。LPIPS oracle对应图像集合的FID只能标 `LPIPS-Oracle集合`，不得称FID最优上限。候选表中的LPIPS/PSNR/SSIM直接从未改变的summary.curves按split/tau关联，不重选、不改原四个LPIPS策略。若不准备提供独立FID选τ策略，selection可null，页面直接显示未新增策略，不能从test最小值补选。

新图交互只控制 `state.fidTau` 的高亮和读数，与旧筛选无关；CSV导出真实14条候选，并携带关联三指标和是否val锁定tau。无新增示例媒体。
