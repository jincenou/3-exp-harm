/* Focused, readable screenshots of the final passed build; does not change UI/data. */
const fs = require('node:fs'), path = require('node:path'), crypto = require('node:crypto');
const {pathToFileURL} = require('node:url');
const {chromium} = require('./runtime/node_modules/playwright-core');
(async () => {
  const latest = JSON.parse(fs.readFileSync(path.join(__dirname, 'latest_browser_acceptance.json')));
  if (!latest.pass || latest.mode !== 'final') throw Error('Final browser acceptance must pass first.');
  const reportPath = path.join(__dirname, latest.path), report = JSON.parse(fs.readFileSync(reportPath));
  const out = path.dirname(reportPath), artifacts = [];
  for (const [file, hash] of Object.entries(report.sourceHashes))
    if (crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, 'page', file))).digest('hex') !== hash) throw Error('Source changed: ' + file);
  const browser = await chromium.launch({headless: true,
    executablePath: path.join(__dirname, 'runtime/browsers/chromium_headless_shell-1193/chrome-linux/headless_shell'),
    args: ['--disable-gpu', '--disable-dev-shm-usage']});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
    await page.goto(pathToFileURL(path.join(__dirname, 'page/index.html')).href, {waitUntil: 'load'});
    const shot = async (name, fullPage = false) => {
      await page.screenshot({path: path.join(out, name + '.png'), fullPage}); artifacts.push(name + '.png');
    };
    const warmThumbnails = async selector => {
      const images = page.locator(selector);
      for (let i = 0; i < await images.count(); i++) {
        await images.nth(i).scrollIntoViewIfNeeded();
        await images.nth(i).evaluate(e => e.decode());
        if (!await images.nth(i).evaluate(e => e.complete && e.naturalWidth > 0)) throw Error('Thumbnail failed to decode.');
      }
      await page.evaluate(() => window.scrollTo({top: 0, behavior: 'instant'}));
      await page.waitForTimeout(150);
    };
    const media = async () => {await page.waitForFunction(() => document.getElementById('mediaState').textContent === '');};
    await warmThumbnails('#frameGrid img');
    await shot('review-overview-1440-all-thumbnails-loaded', true);
    await page.locator('[data-tab="temporal"]').click();
    await warmThumbnails('#sequenceGrid img');
    await shot('review-temporal-summary-1440', true);
    await page.locator('#sequenceGrid [data-sequence]').first().click(); await media();
    await page.locator('#frameSlider').evaluate(e => {e.value = '4'; e.dispatchEvent(new Event('input', {bubbles: true}));});
    await media(); await shot('review-temporal-compare-1440');
    await page.locator('#closeInspector').click();
    await page.locator('[data-tab="controlled"]').click();
    await warmThumbnails('#controlledGrid img');
    await shot('review-controlled-summary-1440', true);
    await page.locator('#controlledGrid [data-controlled]').first().click();
    await page.locator('#sourceLeft').selectOption('input'); await page.locator('#sourceRight').selectOption('input'); await media();
    await shot('review-controlled-inputs-1440');
    await page.locator('#closeInspector').click();
    await page.locator('[data-tab="single"]').click();
    await page.setViewportSize({width: 320, height: 844});
    await page.locator('#frameGrid .frame-card').nth(2).click(); await media();
    await shot('review-detail-320');
  } finally {await browser.close();}
  fs.writeFileSync(path.join(out, 'review_screenshots.json'), JSON.stringify({createdAt: new Date().toISOString(), sourceHashes: report.sourceHashes, artifacts}, null, 2) + '\n');
  console.log(JSON.stringify({out, artifacts}, null, 2));
})().catch(error => {console.error(error); process.exitCode = 1;});
