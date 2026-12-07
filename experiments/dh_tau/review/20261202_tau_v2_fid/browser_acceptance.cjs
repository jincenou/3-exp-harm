/* Real Chromium UI acceptance. Run via run_browser.sh after page generation. */
const fs = require('node:fs');
const fsp = require('node:fs/promises');
const path = require('node:path');
const http = require('node:http');
const crypto = require('node:crypto');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require('../20261202_tau_v1/runtime/node_modules/playwright-core');
const root = __dirname;
const pageRoot = path.join(root, 'page');
const mode = process.argv.includes('--draft') ? 'draft' : 'final';
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const evidence = path.join(root, 'browser_evidence', stamp);
fs.mkdirSync(evidence, {recursive: true});
const report = {schema: 1, startedAt: new Date().toISOString(), mode,
  runtime: JSON.parse(fs.readFileSync(path.join(root, '../20261202_tau_v1/runtime_probe.json'), 'utf8')),
  checks: [], console: [], requestFailures: [], pageErrors: [], downloads: [], screenshots: [],
  notes: ['Headless Chromium, actual DOM/input/download/canvas checks; CPU rendering.',
    'Not a cross-browser or physical touch-device certification.',
    'Accepted browser constraint: file:// comparison-PNG export is disabled with a visible server hint; HTTP export is tested. Offline inspection and CSV remain available.']};
const digest = b => crypto.createHash('sha256').update(b).digest('hex');
const assets = ['index.html', 'styles.css', 'viewer.js', 'data_index.js', 'data_fid.js'];
report.sourceHashes = Object.fromEntries(assets.map(p => [p, digest(fs.readFileSync(path.join(pageRoot, p)))]));
let browser, server, context;

function record(name, status, detail) {
  report.checks.push({name, status, detail});
  console.log(`${status.toUpperCase()} ${name}${detail === undefined ? '' : ' ' + JSON.stringify(detail)}`);
}
async function check(name, fn) {
  try {const detail = await fn(); record(name, 'pass', detail); return detail;}
  catch (error) {record(name, 'fail', error.stack || String(error)); throw error;}
}
async function screenshot(page, name) {
  const target = path.join(evidence, name + '.png');
  const modalOpen = await page.locator('#inspector').evaluate(e => e.open);
  await page.screenshot({path: target, fullPage: !modalOpen});
  report.screenshots.push({name, path: path.relative(root, target), sha256: digest(await fsp.readFile(target))});
}
async function canvasDigest(page) {return digest(await page.locator('#comparisonCanvas').screenshot());}
async function range(page, id, value) {
  await page.locator(id).evaluate((element, next) => {element.value = String(next); element.dispatchEvent(new Event('input', {bubbles: true}));}, value);
  await page.waitForTimeout(100);
}
async function readyMedia(page) {
  await page.waitForFunction(() => {
    const state = document.getElementById('mediaState');
    return state && (state.hidden || getComputedStyle(state).display === 'none' || !state.textContent.trim());
  }, undefined, {timeout: 20000});
  await page.waitForTimeout(100);
}
function parseCSV(text) {
  const rows = []; let row = [], field = '', quote = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '"') {if (quote && text[i + 1] === '"') {field += '"'; i++;} else quote = !quote;}
    else if (c === ',' && !quote) {row.push(field); field = '';}
    else if (c === '\n' && !quote) {row.push(field.replace(/\r$/, '')); rows.push(row); row = []; field = '';}
    else field += c;
  }
  if (field || row.length) {row.push(field); rows.push(row);}
  if (rows.length) rows[0][0] = rows[0][0].replace(/^\uFEFF/, '');
  return rows;
}
async function download(page, selector, label) {
  const promise = page.waitForEvent('download');
  await page.locator(selector).click();
  const item = await promise;
  const output = path.join(evidence, label + '-' + item.suggestedFilename());
  await item.saveAs(output);
  const bytes = await fsp.readFile(output);
  report.downloads.push({label, path: path.relative(root, output), bytes: bytes.length, sha256: digest(bytes)});
  assert.ok(bytes.length > 0);
  return bytes;
}
async function noOverflow(page, name) {
  return check(name, async () => {
    const dimensions = await page.evaluate(() => ({width: innerWidth,
      scrollWidth: document.documentElement.scrollWidth, bodyWidth: document.body.scrollWidth,
      overflowElements: [...document.querySelectorAll('body *')].filter(e => {
        const r = e.getBoundingClientRect(); return r.width && (r.left < -1 || r.right > innerWidth + 1);
      }).slice(0, 12).map(e => ({tag: e.tagName, id: e.id, class: e.className}))}));
    assert.ok(dimensions.scrollWidth <= dimensions.width + 1, JSON.stringify(dimensions));
    return dimensions;
  });
}
async function startServer() {
  const mime = {'.html': 'text/html;charset=utf-8', '.js': 'text/javascript;charset=utf-8',
    '.css': 'text/css;charset=utf-8', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.svg': 'image/svg+xml'};
  server = http.createServer(async (req, res) => {
    try {
      const relative = decodeURIComponent(new URL(req.url, 'http://127.0.0.1').pathname);
      if (relative === '/favicon.ico') {res.writeHead(204); res.end(); return;}
      const file = path.resolve(pageRoot, '.' + (relative === '/' ? '/index.html' : relative));
      if (!file.startsWith(pageRoot + path.sep)) {res.writeHead(403); res.end(); return;}
      const data = await fsp.readFile(file);
      res.writeHead(200, {'Content-Type': mime[path.extname(file)] || 'application/octet-stream', 'Content-Length': data.length});
      res.end(data);
    } catch (error) {res.writeHead(404); res.end(String(error));}
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  return `http://127.0.0.1:${server.address().port}/index.html`;
}

async function workflows(page, transport) {
  const tag = name => transport + ':' + name;
  const state = () => page.evaluate(() => JSON.parse(JSON.stringify(window.TauViewer.state)));
  const ids = () => page.evaluate(() => window.TauViewer.getFiltered().map(r => r.id));
  await page.waitForFunction(() => window.TauViewer && document.querySelectorAll('#frameGrid .frame-card').length);
  const data = await page.evaluate(() => window.__VIZ_DATA__);
  const records = data.records;
  const examples = data.examples.singleIds.map(id => records.find(r => r.id === id));
  const sample = examples.find(r => r.crops?.asset && r.crops?.background) || examples.find(r => r.crops?.asset) || examples[0];
  await check(tag('initial-real-data'), async () => {
    assert.equal(records.length, 1635); assert.equal(data.grid.length, 7);
    assert.equal(await page.locator('#fatal').isVisible(), false);
    assert.equal(await page.locator('#policyCards .policy-card').count(), 4);
    assert.equal(await page.locator('#frameGrid .frame-card').count(), 6);
    assert.equal(data.examples.singleIds.length, 6); assert.equal(data.examples.temporalIds.length, 4); assert.equal(data.examples.controlledIds.length, 3);
    assert.ok((await page.locator('#exampleRule').innerText()).length > 30);
    assert.ok(!(await page.locator('#heroConclusion').innerText()).includes('正在读取'));
    return {records: records.length, scenes: new Set(records.map(r => r.scene)).size,
      temporal: data.temporal.status, controlled: data.controlled.status, region: data.region.status};
  });
  await check(tag('fid-complete-protocol-and-values'), async () => {
    const fid = data.fid;
    assert.equal(fid.status, 'complete'); assert.equal(fid.scope, 'pooled'); assert.equal(fid.featureDims, 2048);
    assert.equal(fid.curves.length, 14); assert.equal(fid.policies.length, 6);
    assert.deepEqual(fid.coverage, {val: 1705, test: 1635});
    assert.equal(fid.selection.locked, true); assert.equal(fid.selection.criterion, 'val_pooled_fid');
    const chosen = fid.curves.filter(r => r.split === 'val').sort((a,b) => a.fid - b.fid || a.tau - b.tau)[0].tau;
    assert.equal(chosen, fid.selection.tau);
    assert.equal(await page.locator('#fidSection').isVisible(), true);
    assert.equal(await page.locator('#fidPolicies tbody tr').count(), 4);
    assert.equal(await page.locator('#fidCandidateTable tbody tr').count(), 14);
    assert.ok((await page.locator('#fidScopeNote').innerText()).includes('pooled FID'));
    assert.ok((await page.locator('#fidInterpretation').innerText()).includes('不是 FID 上限'));
    assert.ok((await page.locator('#fidInterpretation').innerText()).includes('85.75%'));
    const baseline = fid.policies.find(r => r.key === 'default_250'), old = data.summary.policies.find(r => r.key === 'default_250');
    for (const key of ['lpips','psnr','ssim']) assert.equal(baseline[key], old[key]);
    return {protocol:fid.protocolLabel, curves:14, policies:6, validationSelectedTau:chosen};
  });
  await check(tag('fid-controls-keep-original-metrics'), async () => {
    const original = await page.locator('#policyCards').innerHTML(), oldFilter = (await state()).scene;
    for (const tau of data.grid) {
      await page.locator('#fidCandidateSelect').selectOption(String(tau));
      assert.equal((await state()).fidTau, String(tau));
      const selected = data.fid.curves.find(r => r.split === 'test' && r.tau === tau);
      assert.ok((await page.locator('#fidCandidateReadout').innerText()).includes(selected.fid.toFixed(4)));
      assert.equal(await page.locator('#policyCards').innerHTML(), original); assert.equal((await state()).scene, oldFilter);
    }
    await page.locator('#fidPlot [data-fid-tau="250"]').last().click();
    assert.equal((await state()).fidTau, '250');
    await page.locator('#fidCandidateDetails').evaluate(e => {e.open = true;});
    assert.equal(await page.locator('#fidCandidateTable').isVisible(), true);
    await page.locator('#fidCandidateDetails').evaluate(e => {e.open = false;});
    return {candidateSelectRoundtrips:7, plotClick:true, originalPoliciesUnchanged:true};
  });
  await check(tag('fid-csv-original-precision'), async () => {
    const bytes = await download(page, '#exportFID', transport + '-fid'), rows = parseCSV(bytes.toString('utf8'));
    assert.equal(rows.length, 21); const header = rows.shift(), ix = Object.fromEntries(header.map((k,i) => [k,i]));
    for (const r of data.fid.curves) {
      const row = rows.find(x => x[ix.row_type] === 'candidate' && x[ix.split] === r.split && Number(x[ix.tau]) === r.tau);
      assert.ok(row); assert.equal(Number(row[ix.fid_pooled]), r.fid); assert.equal(Number(row[ix.n]), data.fid.coverage[r.split]);
    }
    for (const r of data.fid.policies) {
      const row = rows.find(x => x[ix.row_type] === 'policy' && x[ix.policy] === r.key);
      assert.ok(row); assert.equal(Number(row[ix.fid_pooled]), r.fid);
      for (const metric of ['lpips','psnr','ssim']) if (r[metric] !== null) assert.equal(Number(row[ix[metric + '_scene_equal']]), r[metric]);
    }
    return {records:20, candidates:14, policies:6, bytes:bytes.length};
  });
  for (const width of [1440, 390, 320]) {
    await page.setViewportSize({width, height: width === 1440 ? 1000 : 844});
    await page.waitForTimeout(100); await noOverflow(page, tag('viewport-' + width));
    await screenshot(page, tag('overview-' + width).replace(':', '-'));
    await page.locator(`#frameGrid [data-id="${sample.id}"]`).click(); await readyMedia(page);
    await check(tag('detail-at-' + width), async () => {
      assert.equal(await page.locator('#inspector').evaluate(e => e.open), true);
      const box = await page.locator('#comparisonCanvas').boundingBox();
      assert.ok(box.width > 100 && box.height > 50 && box.x >= 0 && box.x + box.width <= width + 1);
      const close = await page.locator('#closeInspector').boundingBox();
      assert.ok(close.width >= 30 && close.height >= 30);
      return {canvas: box, close};
    });
    await screenshot(page, tag('detail-' + width).replace(':', '-'));
    await page.locator('#closeInspector').click(); await page.locator('#clearFilters').click();
  }
  await page.setViewportSize({width: 1440, height: 1000});
  await check(tag('twenty-filter-roundtrips'), async () => {
    const scenes = [...new Set(records.map(r => r.scene))].sort();
    const mainTable = await page.locator('#policyCards').innerHTML();
    const fixedCurve = await page.locator('#tauCurve').innerHTML();
    for (let i = 0; i < 20; i++) {
      const scene = scenes[i % scenes.length];
      await page.locator('#filterScene').selectOption(scene);
      assert.deepEqual((await ids()).sort(), records.filter(r => r.scene === scene).map(r => r.id).sort());
      assert.deepEqual(await page.locator('#frameGrid .frame-card').evaluateAll(els => els.map(e => e.dataset.id)), data.examples.singleIds);
      assert.equal(await page.locator('#policyCards').innerHTML(), mainTable);
      assert.equal(await page.locator('#tauCurve').innerHTML(), fixedCurve);
      await page.locator('#filterScene').selectOption(''); assert.equal((await ids()).length, records.length);
    }
    return {roundtrips: 20, restoredCount: records.length, mainTableAndCurveUnchanged: true, sixExamplesUnchanged: true};
  });
  await check(tag('chart-filter-linking'), async () => {
    const tau = data.grid.find(t => t !== 250 && records.some(r => r.oracleTau === t));
    await page.locator(`#tauCurve [data-tau="${tau}"]`).last().click();
    assert.equal(await page.locator('#filterTau').inputValue(), String(tau));
    assert.deepEqual((await ids()).sort(), records.filter(r => r.oracleTau === tau).map(r => r.id).sort());
    assert.equal(await page.locator(`#winnerBars [data-tau="${tau}"]`).getAttribute('aria-pressed'), 'true');
    await page.locator(`#winnerBars [data-tau="${tau}"]`).click(); assert.equal((await ids()).length, records.length);
    await page.locator(`#sceneGains [data-scene="${sample.scene}"]`).click();
    assert.equal(await page.locator('#filterScene').inputValue(), sample.scene);
    assert.deepEqual((await ids()).sort(), records.filter(r => r.scene === sample.scene).map(r => r.id).sort());
    await page.locator('#filterEdited').selectOption('true');
    assert.deepEqual((await ids()).sort(), records.filter(r => r.scene === sample.scene && r.edited).map(r => r.id).sort());
    await page.locator('#clearFilters').click();
    await page.locator('#metricSelect').selectOption('psnr');
    assert.ok((await page.locator('#tauCurve').textContent()).includes('PSNR'));
    await page.locator('#metricSelect').selectOption('lpips');
    return {tau, scene: sample.scene, edited: true};
  });
  await check(tag('full-data-chart-numerical-consistency'), async () => {
    for (const tau of data.grid) assert.equal(Number(await page.locator(`#winnerBars [data-tau="${tau}"] .count`).innerText()), records.filter(r => r.oracleTau === tau).length);
    for (const scene of new Set(records.map(r => r.scene))) {
      const members = records.filter(r => r.scene === scene), mean = members.reduce((s, r) => s + r.delta, 0) / members.length;
      assert.equal(await page.locator(`#sceneGains [data-scene="${scene}"] strong`).innerText(), mean.toFixed(6));
    }
    for (const distribution of ['delta', 'margin']) {
      await page.locator('#distributionSelect').selectOption(distribution);
      const counts = await page.locator('#gainDistribution rect title').allTextContents();
      assert.equal(counts.length, 14); assert.equal(counts.reduce((s, t) => s + Number(t.match(/：(\d+) 帧/)[1]), 0), records.length);
    }
    await page.locator('#distributionSelect').selectOption('delta');
    const zero = data.grid.find(t => !records.some(r => r.oracleTau === t));
    if (zero !== undefined) {
      await page.locator('#filterTau').selectOption(String(zero));
      assert.ok((await page.locator('#gainDistribution').innerText()).includes('没有样本'));
      assert.equal((await ids()).length, 0); await page.locator('#clearFilters').click();
    }
    return {histogramTotal: records.length, perSceneMeansVerified: true, winnerCountsVerified: true};
  });
  await check(tag('region-and-input-baseline-disclosure'), async () => {
    assert.equal(data.region.status, 'complete');
    assert.equal(await page.locator('#regionSummary').isVisible(), true);
    const expected = (data.region.summary.disagreement_fraction * 100).toFixed(2) + '%';
    assert.ok((await page.locator('#regionSummary .region-value').innerText()).includes(expected));
    assert.ok((await page.locator('#regionSummary').innerText()).includes(String(data.region.summary.paired_frames)));
    assert.equal(await page.locator('#regionSummary .region-scene-grid > div').count(), 4);
    assert.ok((await page.locator('#policyFootnote').innerText()).includes('未修复输入'));
    return {pairedFrames: data.region.summary.paired_frames, differentTauFraction: expected};
  });
  await check(tag('filtered-csv-full-precision'), async () => {
    await page.locator('#filterScene').selectOption(sample.scene);
    const bytes = await download(page, '#exportFiltered', tag('filtered').replace(':', '-'));
    const csv = parseCSV(bytes.toString('utf8')), headers = csv.shift();
    const expected = records.filter(r => r.scene === sample.scene).sort((a, b) => a.id.localeCompare(b.id));
    assert.equal(csv.length, expected.length); assert.deepEqual(csv.map(r => r[0]), expected.map(r => r.id));
    for (let i = 0; i < csv.length; i++) for (const tau of data.grid) for (const m of ['lpips', 'psnr', 'ssim'])
      assert.equal(Number(csv[i][headers.indexOf(`tau_${tau}_${m}`)]), expected[i].metrics[tau][m]);
    const all = parseCSV((await download(page, '#exportAll', tag('all').replace(':', '-'))).toString('utf8'));
    assert.equal(all.length - 1, 1635); assert.equal((await state()).scene, sample.scene);
    await page.locator('#clearFilters').click(); return {rows: csv.length, allRows: all.length - 1, columns: headers.length, allCandidateMetricsExact: true};
  });
  await check(tag('ten-detail-open-close-roundtrips'), async () => {
    for (let i = 0; i < 10; i++) {
      await page.locator('#frameGrid .frame-card').nth(i % 2).click(); await readyMedia(page);
      assert.equal(await page.locator('dialog[open]').count(), 1);
      if (i % 2) await page.keyboard.press('Escape'); else await page.locator('#closeInspector').click();
      assert.equal(await page.locator('dialog[open]').count(), 0); assert.equal((await state()).open, false);
    }
    await page.waitForTimeout(100);
    assert.equal(await page.evaluate(() => window.__ACCEPTANCE_RAF__.live.size), 0);
    await page.locator('#frameGrid .frame-card').first().click(); await readyMedia(page);
    await page.locator('#nextDetail').click(); await readyMedia(page); assert.equal((await state()).detailId, data.examples.singleIds[1]);
    await page.locator('#previousDetail').click(); await readyMedia(page); assert.equal((await state()).detailId, data.examples.singleIds[0]);
    await page.locator('#randomFrame').click(); await readyMedia(page); assert.ok(data.examples.singleIds.includes((await state()).detailId));
    await page.locator('#closeInspector').click();
    return {roundtrips: 10, pendingAnimationFramesAfterClose: 0};
  });
  await page.locator(`#frameGrid [data-id="${sample.id}"]`).click(); await readyMedia(page);
  await check(tag('sources-zoom-pan-crops-wipe'), async () => {
    await page.locator('#sourceLeft').selectOption('input'); await page.locator('#sourceRight').selectOption('gt'); await readyMedia(page);
    assert.equal((await state()).lastMediaKey, sample.images.input + '|' + sample.images.gt);
    const base = await canvasDigest(page);
    await page.locator('#comparisonCanvas').hover(); await page.mouse.wheel(0, -400); await page.waitForTimeout(100);
    assert.ok((await state()).zoom > 1); assert.notEqual(await canvasDigest(page), base);
    const box = await page.locator('#comparisonCanvas').boundingBox();
    await page.mouse.move(box.x + box.width * .25, box.y + box.height * .5); await page.mouse.down();
    await page.mouse.move(box.x + box.width * .25 + 45, box.y + box.height * .5 + 20, {steps: 5}); await page.mouse.up();
    assert.ok(Math.abs((await state()).panX) > 0.01);
    await page.locator('#resetView').click(); assert.equal((await state()).zoom, 1); assert.equal((await state()).panX, 0);
    for (const crop of ['asset', 'background']) {
      if (!sample.crops?.[crop]) {record(tag('crop-' + crop), 'pending', 'No audited region in current index; final generation must supply this check.'); continue;}
      await page.locator('#cropSelect').selectOption(crop); await page.waitForTimeout(100);
      assert.equal((await state()).crop, crop); assert.notEqual(await canvasDigest(page), base);
      await screenshot(page, tag('crop-' + crop).replace(':', '-'));
    }
    await page.locator('#cropSelect').selectOption('full'); await page.locator('#viewMode').selectOption('wipe');
    const wipeBefore = await canvasDigest(page); await range(page, '#wipeRange', 30);
    assert.equal((await state()).wipe, 30); assert.notEqual(await canvasDigest(page), wipeBefore);
    await page.locator('#swapSources').click(); await readyMedia(page);
    assert.equal((await state()).left, 'gt'); assert.equal((await state()).right, 'input');
    await screenshot(page, tag('wipe-zoom').replace(':', '-'));
    return {sample: sample.id, crops: sample.crops};
  });
  if (transport === 'file') {
    await check(tag('offline-png-export-browser-constraint-visible'), async () => {
      assert.equal(await page.locator('#exportComparison').isDisabled(), true);
      assert.equal(await page.locator('#localExportNote').isVisible(), true);
      const text = await page.locator('#localExportNote').innerText(); assert.ok(text.includes('本地服务器'));
      return {offlineComparisonPNGSupported: false, visibleGuidance: text};
    });
  } else {
    await check(tag('png-current-canvas-byte-exact'), async () => {
      assert.equal(await page.locator('#exportComparison').isDisabled(), false);
      const expected = Buffer.from((await page.locator('#comparisonCanvas').evaluate(c => c.toDataURL('image/png'))).split(',')[1], 'base64');
      const downloaded = await download(page, '#exportComparison', tag('comparison').replace(':', '-'));
      assert.equal(digest(downloaded), digest(expected)); return {bytes: downloaded.length, exactCanvasPNG: true};
    });
  }
  if (transport === 'http') {
    await check(tag('original-png-download-byte-exact'), async () => {
      const bytes = await download(page, '#leftOriginal', tag('original').replace(':', '-'));
      const expected = await fsp.readFile(path.join(pageRoot, sample.images.gt));
      assert.equal(digest(bytes), digest(expected)); return {bytes: bytes.length, originalPNGUnchanged: true};
    });
  } else {
    await check(tag('offline-original-png-opens-and-decodes'), async () => {
      const popupPromise = page.waitForEvent('popup'); await page.locator('#leftOriginal').click();
      const popup = await popupPromise; await popup.waitForLoadState('load');
      assert.equal(popup.url(), pathToFileURL(path.join(pageRoot, sample.images.gt)).href);
      await popup.waitForFunction(() => document.querySelector('img')?.naturalWidth === 1024);
      const dimensions = await popup.locator('img').evaluate(e => ({width: e.naturalWidth, height: e.naturalHeight}));
      assert.deepEqual(dimensions, {width: 1024, height: 576}); await popup.close();
      return {...dimensions, directDownloadEvent: false, behavior: 'Opens original PNG; user may save the opened image.'};
    });
  }
  await check(tag('fullscreen-retains-state'), async () => {
    const before = await state(); await page.locator('#fullScreen').click(); await page.waitForTimeout(150);
    const entered = await page.evaluate(() => Boolean(document.fullscreenElement) || window.TauViewer.state.fallbackFullscreen);
    assert.equal(entered, true); assert.equal((await state()).detailId, before.detailId);
    await page.locator('#fullScreen').click(); await page.waitForTimeout(150);
    assert.equal(await page.evaluate(() => Boolean(document.fullscreenElement) || window.TauViewer.state.fallbackFullscreen), false);
  });
  await page.locator('#closeInspector').click(); await page.locator('#clearFilters').click();
  await page.locator('[data-tab="temporal"]').click();
  await check(tag('temporal-same-exposure-layout-progress'), async () => {
    assert.equal(data.temporal.status, 'complete'); assert.equal(await page.locator('#sequenceGrid [data-sequence]').count(), 4);
    for (const protocol of ['A', 'B']) assert.equal(await page.locator(`#temporalCurve${protocol} circle`).count(), 7);
    const sequence = data.temporal.sequences.find(s => s.id === data.examples.temporalIds[0]);
    await page.locator('#sequenceGrid [data-sequence]').first().click(); await readyMedia(page);
    await page.locator('#viewMode').selectOption('side'); await range(page, '#frameSlider', 4); await readyMedia(page);
    const before = await state(), frame = sequence.frames[4];
    assert.equal(before.frameIndex, 4); assert.equal(before.lastMediaKey, frame.images[before.left] + '|' + frame.images[before.right]);
    assert.ok((await page.locator('#frameTime').innerText()).includes('历史 4 帧'));
    await page.locator('#viewMode').selectOption('wipe'); assert.equal((await state()).frameIndex, 4); assert.equal((await state()).playTime, before.playTime);
    await page.setViewportSize({width: 390, height: 844}); await page.waitForTimeout(100);
    assert.equal((await state()).frameIndex, 4); await page.locator('#viewMode').selectOption('side');
    assert.equal((await state()).frameIndex, 4); await screenshot(page, tag('temporal-mobile').replace(':', '-'));
    await page.setViewportSize({width: 1440, height: 1000}); await range(page, '#frameSlider', 0);
    await page.locator('#loopPlayback').check(); await page.locator('#playSpeed').selectOption('0.5');
    await page.locator('#playPause').click(); await page.waitForTimeout(180);
    assert.equal((await state()).playing, true); assert.ok((await state()).playTime > 0);
    const during = await state(); await page.locator('#viewMode').selectOption('wipe');
    assert.equal((await state()).playing, true); assert.ok((await state()).playTime > 0);
    assert.ok(await page.evaluate(() => window.__ACCEPTANCE_RAF__.live.size <= 1));
    await page.locator('#playPause').click(); const paused = await state(); await page.waitForTimeout(150);
    assert.equal((await state()).playTime, paused.playTime);
    await page.locator('#loopPlayback').uncheck(); await page.locator('#closeInspector').click();
    assert.equal(await page.evaluate(() => window.__ACCEPTANCE_RAF__.live.size), 0);
    return {sequence: sequence.id, inspectedFrameIndex: 4, trueTimestampUs: sequence.timestampsUs[4], playbackTimeBeforeLayout: during.playTime};
  });
  await page.locator('[data-tab="controlled"]').click();
  await check(tag('controlled-matched-content-versions'), async () => {
    assert.equal(data.controlled.status, 'complete'); assert.equal(data.controlled.records.length, 24);
    assert.equal(await page.locator('#controlledGrid [data-controlled]').count(), 3);
    const inputRows = page.locator('#controlledStrategies tbody tr').filter({hasText: '输入渲染'});
    assert.ok(await inputRows.count() > 0);
    for (const value of await inputRows.evaluateAll(els => els.map(e => e.querySelector('td:last-child').textContent.trim()))) assert.equal(value, '—');
    await page.locator('#controlledGrid [data-controlled]').first().click(); await readyMedia(page);
    await page.locator('#sourceLeft').selectOption('input'); await page.locator('#sourceRight').selectOption('input'); await readyMedia(page);
    const row = data.controlled.records.find(r => r.id === data.examples.controlledIds[0]);
    assert.equal((await state()).lastMediaKey, row.images.production.input + '|' + row.images.step5000.input);
    assert.equal(await page.locator('#detailMetrics tbody tr').count(), 14);
    await page.locator('#sourceLeft').selectOption('gt'); await page.locator('#sourceRight').selectOption('gt'); await readyMedia(page);
    assert.equal(row.images.production.gt, row.images.step5000.gt);
    await screenshot(page, tag('controlled').replace(':', '-')); await page.locator('#closeInspector').click();
    return {matchedViews: 24, id: row.id};
  });
  await page.locator('[data-tab="single"]').click();
  await noOverflow(page, tag('final-resize-desktop'));
  const pending = ['temporal', 'controlled', 'region', 'fid'].filter(name => data[name]?.status !== 'complete');
  if (pending.length) record(tag('all-supplements-final'), mode === 'final' ? 'fail' : 'pending', pending);
  else record(tag('all-supplements-final'), 'pass', ['temporal', 'controlled', 'region', 'fid']);
}

(async () => {
  await check('v1-source-unchanged', async () => {
    const receipt = JSON.parse(fs.readFileSync(path.join(root, 'base_copy_receipt.json'), 'utf8'));
    for (const item of receipt.baseFiles) assert.equal(digest(fs.readFileSync(path.join(receipt.source, item.path))), item.sha256);
    assert.equal(digest(fs.readFileSync(path.join(pageRoot,'data_index.js'))), receipt.baseFiles.find(r => r.path === 'data_index.js').sha256);
    return {baseFiles:receipt.baseFiles.length, originalMetadataUnchanged:true};
  });
  const httpURL = await startServer();
  browser = await chromium.launch({headless: true,
    executablePath: path.join(root, '../20261202_tau_v1/runtime/browsers/chromium_headless_shell-1193/chrome-linux/headless_shell'),
    args: ['--disable-gpu', '--disable-dev-shm-usage']});
  report.actualBrowserVersion = browser.version();
  for (const [transport, url] of [['http', httpURL], ['file', pathToFileURL(path.join(pageRoot, 'index.html')).href]]) {
    if (transport === 'file') {await new Promise(resolve => server.close(resolve)); server = undefined;}
    context = await browser.newContext({viewport: {width: 1440, height: 1000}, deviceScaleFactor: 1,
      locale: 'zh-CN', acceptDownloads: true});
    await context.addInitScript(() => {
      const rawRAF = window.requestAnimationFrame.bind(window), rawCancel = window.cancelAnimationFrame.bind(window);
      const live = new Set(); window.__ACCEPTANCE_RAF__ = {live, max: 0, scheduled: 0};
      window.requestAnimationFrame = callback => {let id; id = rawRAF(time => {live.delete(id); callback(time);});
        live.add(id); window.__ACCEPTANCE_RAF__.scheduled++; window.__ACCEPTANCE_RAF__.max = Math.max(live.size, window.__ACCEPTANCE_RAF__.max); return id;};
      window.cancelAnimationFrame = id => {live.delete(id); return rawCancel(id);};
    });
    await context.route('**/*', route => {
      const target = route.request().url();
      if (/^(file:|data:|blob:|http:\/\/127\.0\.0\.1:)/.test(target)) route.continue();
      else {report.requestFailures.push({transport, url: target, error: 'unexpected external request blocked'}); route.abort();}
    });
    const page = await context.newPage();
    page.on('console', msg => {if (['error', 'warning'].includes(msg.type())) report.console.push({transport, type: msg.type(), text: msg.text()});});
    page.on('pageerror', error => report.pageErrors.push({transport, error: String(error)}));
    page.on('requestfailed', req => report.requestFailures.push({transport, url: req.url(), error: req.failure()?.errorText}));
    try {
      await page.goto(url, {waitUntil: 'load', timeout: 45000});
      await workflows(page, transport);
    } catch (error) {
      if (!report.checks.some(c => c.status === 'fail' && String(c.detail).includes(error.message))) record(transport + ':workflow', 'fail', String(error));
      await screenshot(page, transport + '-failure').catch(() => {});
    } finally {await context.close(); context = undefined;}
  }
})().catch(error => record('infrastructure', 'fail', error.stack || String(error))).finally(async () => {
  if (context) await context.close().catch(() => {});
  if (browser) await browser.close().catch(() => {});
  if (server) await new Promise(resolve => server.close(resolve));
  report.finishedAt = new Date().toISOString();
  for (const file of assets) {
    const after = digest(fs.readFileSync(path.join(pageRoot, file)));
    if (after !== report.sourceHashes[file]) record('source-stability:' + file, 'fail', 'Source changed during acceptance; rerun required.');
  }
  record('console-errors', report.console.some(x => x.type === 'error') || report.pageErrors.length ? 'fail' : 'pass',
    {console: report.console, pageErrors: report.pageErrors});
  const unexpected = report.requestFailures.filter(x => !String(x.error).includes('ERR_ABORTED'));
  record('network-failures', unexpected.length ? 'fail' : 'pass', unexpected);
  report.pass = report.checks.length > 2 && report.checks.every(c => c.status !== 'fail');
  report.readyForHandoff = mode === 'final' && report.pass && report.checks.every(c => c.status === 'pass');
  fs.writeFileSync(path.join(evidence, 'acceptance.json'), JSON.stringify(report, null, 2) + '\n');
  fs.writeFileSync(path.join(root, 'latest_browser_acceptance.json'), JSON.stringify({path: path.relative(root, path.join(evidence, 'acceptance.json')), pass: report.pass, mode}, null, 2) + '\n');
  console.log('ACCEPTANCE_REPORT ' + path.join(evidence, 'acceptance.json'));
  process.exitCode = report.pass ? 0 : 1;
});
