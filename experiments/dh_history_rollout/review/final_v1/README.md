# 完整离线审片页

入口：[page/index.html](page/index.html)。包含28个条件、56段主/扰动视频及兼容预览、993个不同物理曝光、252张全局曲线；报告与实例曲线在页面底部“实验结果报告”及其关联文档中。

直接打开入口，或把整个page目录复制到本地后打开。需要HTTP播放时，在page目录执行 `python -m http.server 4173 --bind 127.0.0.1`，再使用本机浏览器或IDE端口转发访问。无需联网，也不发布到外部网站。

[静态验收](static_verification.json)与[浏览器验收](browser_acceptance/acceptance.json)均通过。浏览器测试使用本机Chromium 140；三个视口截图同在browser_acceptance。原科学指标来自PNG，MP4/WebM只用于观看。完整复现需要原工程、数据和权重；page仅为独立查看包。
