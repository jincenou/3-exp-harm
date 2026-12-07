const fs = require('node:fs'), path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('./runtime/node_modules/playwright-core');
(async () => {
  const out = path.join(__dirname, 'layout_probe', new Date().toISOString().replace(/[:.]/g, '-'));
  fs.mkdirSync(out, {recursive: true});
  const browser = await chromium.launch({headless: true,
    executablePath: path.join(__dirname, 'runtime/browsers/chromium_headless_shell-1193/chrome-linux/headless_shell'),
    args: ['--disable-gpu', '--disable-dev-shm-usage']});
  const result = {purpose: 'intermediate layout probe, not final acceptance', errors: [], viewports: []};
  try {
    const page = await browser.newPage();
    page.on('pageerror', error => result.errors.push(String(error)));
    page.on('console', message => {if (message.type() === 'error') result.errors.push(message.text());});
    await page.goto(pathToFileURL(path.join(__dirname, 'page/index.html')).href, {waitUntil: 'load'});
    for (const width of [1440, 390, 320]) {
      await page.setViewportSize({width, height: width === 1440 ? 1000 : 844});
      await page.waitForTimeout(200);
      await page.screenshot({path: path.join(out, `viewport_${width}.png`)});
      result.viewports.push(await page.evaluate(() => ({width: innerWidth, scrollWidth: document.documentElement.scrollWidth,
        title: document.title, headingHeight: document.querySelector('h1')?.getBoundingClientRect().height,
        overflowing: [...document.querySelectorAll('body *')].filter(e => {const r = e.getBoundingClientRect(); return r.width && (r.right > innerWidth + 1 || r.left < -1);}).slice(0, 15).map(e => ({id: e.id, class: e.className, tag: e.tagName}))})));
    }
  } finally {await browser.close();}
  fs.writeFileSync(path.join(out, 'probe.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify({out, ...result}, null, 2));
})().catch(error => {console.error(error); process.exitCode = 1;});
