const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const runtime='/mnt/ojc/workplace2/dh_tau/review/20261202_tau_v1/runtime';
const {chromium}=require(runtime+'/node_modules/playwright-core');
const root='/mnt/ojc/workplace2/dh_history_rollout';
const src=root+'/exports/视觉问题_Mac离线查看_v1';
const out=root+'/audit/visual_mac_browser_v1';fs.mkdirSync(out,{recursive:true});
const report={checks:[],errors:[],network_requests:[]};
(async()=>{let browser;try{
 browser=await chromium.launch({headless:true,executablePath:runtime+'/browsers/chromium_headless_shell-1193/chrome-linux/headless_shell',
   args:['--disable-gpu','--disable-dev-shm-usage'],env:{...process.env,LD_LIBRARY_PATH:runtime+'/sysroot/usr/lib/x86_64-linux-gnu',FONTCONFIG_FILE:runtime+'/fonts.conf'}});
 const context=await browser.newContext({offline:true});const page=await context.newPage();
 page.on('pageerror',e=>report.errors.push(e.message));
 page.on('request',r=>{if(/^https?:/.test(r.url()))report.network_requests.push(r.url());});
 await page.goto(pathToFileURL(src+'/打开查看.html').href);
 await page.waitForFunction(()=>Array.from(document.images).every(im=>im.complete&&im.naturalWidth>0));
 assert.equal(await page.locator('section').count(),5);assert.equal(await page.locator('img').count(),14);
 for(let i=0;i<10;i++){const summary=page.locator('details summary').first();await summary.click();assert.equal(await page.locator('details').first().evaluate(e=>e.open),true);await summary.click();}
 report.checks.push('file-url-offline-all-14-images-and-10-detail-toggle-roundtrips');
 for(const width of [1440,390,320]){await page.setViewportSize({width,height:1000});
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
   await page.locator('nav a[href="#rails"]').click();assert.ok(page.url().endsWith('#rails'));
   await page.locator('#rails .back').click();await page.waitForTimeout(350);
   await page.screenshot({path:out+`/viewport-${width}.png`});
 }
 report.checks.push('navigation-and-no-overflow-1440-390-320');
 const pop=page.waitForEvent('popup');await page.locator('#people figure a').first().click();
 const imgPage=await pop;await imgPage.waitForLoadState('load');assert.ok(imgPage.url().endsWith('.png'));await imgPage.close();
 assert.equal(report.errors.length,0);assert.equal(report.network_requests.length,0);
 report.checks.push('original-png-opens-no-js-errors-no-network');report.status='passed';report.browser=browser.version();
}catch(e){report.status='failed';report.failure=e.stack;process.exitCode=1;}finally{if(browser)await browser.close();fs.writeFileSync(out+'/receipt.json',JSON.stringify(report,null,2));console.log(JSON.stringify(report));}})();
