# 时间步实验交互页数据契约

交付目录：`/mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1`，页面位于 `page/`，中文、零构建、classic script、所有媒体相对路径，可离线打开。研究素材与冻结代码只读；页面生成器输出新目录，可对本次尚未交付的目录迭代，复跑成品另建版本。

权威主结果为 `reports/test_policies.csv`、`candidate_scene_equal.csv`、`test_frame_choices_and_regret.csv` 和 `audit/selection.json`。最终补充来自各目录的真实 `summary.json` / CSV。页面不重新选验证集参数，不将显示用四舍五入数用于统计。

索引由脚本生成 `page/data_index.js`，赋值 `window.__VIZ_DATA__`。不使用fetch、本地ES module或外部CDN。数据量约1635主帧，全部主帧指标首屏可载入；根据用户最终要求，仅携带6个主实验、4个时序片段、3个同内容视角的代表媒体；所有1635/48/24条统计metadata仍保留。图像按选择懒加载，全分辨率PNG，不以有损预览代替细节比较。输入和GT按主实验RGB/LANCZOS预处理到1024×576；输出PNG按原字节复制。媒体在包内，禁止指向包外原始路径。可另生成轻量缩略图，明确只用于卡片。

根对象字段：

| 字段 | 类型 / 含义 |
|---|---|
| schema | 数字1 |
| grid | `[50,100,175,250,350,500,750]` |
| meta | `{title, generatedAt, globalTau, width:1024,height:576, testFrames:1635,testScenes:4, protocol, caveats:[]}` |
| summary | `{policies:[{key,label,lpips,psnr,ssim}], curves:[{split,tau,lpips,psnr,ssim}], oracleGain,oracleGainPercent,groupGain,rGroup,winnerCounts:{tau:count}}`，主指标全部场景等权 |
| records | 全部1635测试帧数组，见下表；排序固定按id |
| temporal | `{status:'complete'或'pending', strategies:[], sequences:[]}`，补充实际完成后更新；成品必须complete |
| controlled | `{status:'complete'或'pending', summary:[],records:[], selection:{...}}`，24个真实test视角，成品必须complete |
| region | `{status:'complete'或'pending',summary:{...}}`，crop附加到各主帧；成品必须complete |

主 records 中每条：

| 字段 | 含义 / 单位 |
|---|---|
| id,scene,camera | exposure ID、场景、相机 |
| edited | 布尔值；不作为质量等级 |
| inputLpips, oracleTau, delta, margin, qualityGroup | 输入到GT LPIPS；GT最优τ；相对global余量；最佳与次佳差；验证集阈值确定的GT离线分组 |
| metrics | 以tau字符串为key，每值`{lpips,psnr,ssim}`；PSNR单位dB，LPIPS/SSIM无量纲 |
| inputMetrics | `{lpips,psnr,ssim}` |
| images | 仅selectedExample为true的6个案例有媒体，其余为空；`{input:'media/..png',gt:'media/..png','50':'media/..png',...}` |
| selectedExample | 布尔值；只决定是否带媒体，不筛掉统计记录 |
| thumbnail | 可选，相对路径，仅用于卡片 |
| crops | `{asset:[x0,y0,x1,y1]或null,background:[x0,y0,x1,y1]或null}`，1024×576像素坐标。asset优先采用实际core保存的roi；background必须来自区域诊断的审计tile，不臆造背景 |

时序每条 sequence：`{id,scene,camera,timestampsUs:[],frames:[{id,images:{input,gt,'50',...},metrics:{tau:{lpips,psnr,ssim}},historyFrames:0或4}]}`。仅展示各tau完整B轨迹，播放时保留真实时间间隔；时间轴以序列首帧为0秒，帧号UI从1开始。没有逐帧拼接的B oracle。对照两侧共用唯一帧索引和RAF，图像序列播放无需多视频解码器。A的统计策略只作独立说明，不冒充可执行滚动视频。

controlled每条：`{id,scene,camera,images:{production:{input,gt,'50',...},step5000:{input,gt,'50',...}},metrics:{production:{tau:{lpips,psnr,ssim}},step5000:{tau:{lpips,psnr,ssim}}},inputMetrics:{production:{...},step5000:{...}}}`。同视角GT相同，区分选定固定值与GT事后上限；不称为同一训练轨迹的纯因果实验。

页面设计：暗色对照画面、高对比数值，一套青绿选中语义、琥珀提示GT诊断。以全量数据和图表为主：策略指标、val/test候选曲线、赢家频次、逐场景余量、Δ与margin分布；场景/edited/GT赢家筛选只影响描述图，主曲线和主指标保持全量场景等权。原24条分页全量图库取消。

代表媒体规则：主实验6例（固定hash的4个场景例、最大oracle收益例、250/350近乎并列例），时序每测试场景固定1条B轨迹共4例，controlled按原固定panel的3个测试视角。`examples`保存选例ID与规则；对应记录`selectedExample=true`。其余主帧、序列和受控视角继续保留完整指标，但没有可点击媒体入口。代表例不随统计筛选更换，也不参与选择规则调优。详情提供input/GT/7tau来源、并排/滑动、同步缩放平移、全图/真实asset或背景裁剪、重置和导出。时序A/B曲线使用完整历史test数据，B的4段对照只作视觉示例；controlled前置完整策略表与负收益结论。

交付附receipt.json、summary_stats.json、生成器、使用说明、脚本验收和浏览器1440/390/320、筛选/对照/时序/导出/file离线点验记录。所有未完成补充的pending状态必须在正式交付前真实填充并再验收。
