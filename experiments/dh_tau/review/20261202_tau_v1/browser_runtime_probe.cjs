const fs = require('node:fs');
const path = require('node:path');
process.env.PLAYWRIGHT_BROWSERS_PATH = path.join(__dirname, 'runtime/browsers');
const {chromium} = require('./runtime/node_modules/playwright-core');
(async () => {
  const executablePath = path.join(__dirname, 'runtime/browsers/chromium_headless_shell-1193/chrome-linux/headless_shell');
  const browser = await chromium.launch({headless: true, executablePath, args: ['--disable-gpu', '--disable-dev-shm-usage']});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
    await page.setContent('<!DOCTYPE html><html><head><title>Runtime probe</title></head><body><h1>Chromium runtime OK 浏览器测试</h1></body></html>');
    await page.screenshot({path: path.join(__dirname, 'runtime_probe.png')});
    const record = {verifiedAt: new Date().toISOString(), node: process.execPath,
      nodeVersion: process.version, playwrightVersion: require('./runtime/node_modules/playwright-core/package.json').version,
      chromiumVersion: browser.version(), chromiumExecutable: executablePath,
      probeTitle: await page.title(), probeRenderedText: await page.locator('h1').innerText(),
      probeTextContent: await page.locator('h1').textContent(),
      probeBox: await page.locator('h1').boundingBox(),
      cpuOnly: true, pageAcceptancePerformed: false};
    fs.writeFileSync(path.join(__dirname, 'runtime_probe.json'), JSON.stringify(record, null, 2) + '\n');
    console.log(JSON.stringify(record, null, 2));
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
