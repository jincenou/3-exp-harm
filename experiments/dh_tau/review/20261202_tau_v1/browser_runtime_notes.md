# 本地浏览器验收环境

此目录内的浏览器工具只用于页面验收；可移交页面为 `page/`，不需要附带浏览器运行时。

宿主为 Ubuntu 20.04，无 PATH 内 Node、浏览器、字体。已复用 VS Code 自带 Node v24.22.1，并将 Playwright 1.55.1、Chromium Headless Shell 140.0.7339.186、8 个缺失动态库和 DejaVu / 文泉驿微米黑字体放入本目录的 `runtime/`。没有执行系统包安装、没有修改已有 conda 或 VS Code 环境。包来源与 SHA 在 `runtime/package_receipt.json`、`runtime/isolated_debs_receipt.json`；实际启动记录为 `runtime_probe.json`，中英文探针截图为 `runtime_probe.png`。

本机验收入口：

```bash
bash /mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1/run_browser.sh /mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1/browser_acceptance.cjs
```

脚本读取页面后启动仅监听 `127.0.0.1` 的临时 HTTP 服务，检查后关闭服务，再通过 `file://` 独立重复检查；浏览器和服务都在 `finally` 清理。浏览器只允许本地资源，不访问外部网站，关闭 GPU。Chromium IPC 需要在当前工具环境中经 `require_escalated` 运行。该权限仅作用于验收进程，不授权其他写入。

每轮证据保存到 `browser_evidence/<UTC时间>/`，包含截图、真实下载文件、控制台和请求记录、输入源码 SHA、逐项结果。`latest_browser_acceptance.json` 指向最新报告。`readyForHandoff=true` 才表示该轮完成最终验收；`--draft` 只用于中间检查。`layout_probe/` 是已运行的中间首屏检查，不能替代完整验收。

这是单一 Chromium 引擎的真实浏览器运行检查，移动宽度使用 390 / 320 CSS 像素模拟；不等同于对真实手机触摸硬件或其他浏览器引擎的认证。
