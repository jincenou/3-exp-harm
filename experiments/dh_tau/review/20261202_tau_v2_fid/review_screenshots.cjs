const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {pathToFileURL} = require('node:url');
const {chromium} = require('../20261202_tau_v1/runtime/node_modules/playwright-core');
const root = __dirname, entry = path.join(root,'page/index.html');
const latest = JSON.parse(fs.readFileSync(path.join(root,'latest_browser_acceptance.json'),'utf8'));
const acceptancePath = path.join(root,latest.path), acceptance = JSON.parse(fs.readFileSync(acceptancePath,'utf8'));
if (!acceptance.readyForHandoff) throw new Error('Final passing browser acceptance required');
const destination = path.dirname(acceptancePath), captures=[];
const sha = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
for (const [file,digest] of Object.entries(acceptance.sourceHashes)) if (sha(path.join(root,'page',file))!==digest) throw new Error('Source changed: '+file);
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:path.join(root,'../20261202_tau_v1/runtime/browsers/chromium_headless_shell-1193/chrome-linux/headless_shell'),args:['--disable-gpu','--disable-dev-shm-usage']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:1,locale:'zh-CN'});
  await page.goto(pathToFileURL(entry).href,{waitUntil:'load'});
  await page.waitForFunction(()=>window.TauViewer&&window.__VIZ_DATA__.fid.status==='complete');
  await page.evaluate(()=>document.fonts.ready);
  for (const width of [1440,390,320]){
   await page.setViewportSize({width,height:width===1440?1000:844});
   await page.locator('#fidSection').scrollIntoViewIfNeeded();
   await page.waitForTimeout(250);
   const file=path.join(destination,`review-fid-section-${width}.png`);
   await page.locator('#fidSection').screenshot({path:file});
   const dims=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth}));
   if(dims.width!==dims.scrollWidth)throw new Error(JSON.stringify(dims));
   captures.push({path:path.relative(root,file),sha256:sha(file),viewport:width});
  }
  await page.setViewportSize({width:1440,height:1000});
  const images=page.locator('#frameGrid img');
  for(let i=0;i<await images.count();i++){
   await images.nth(i).scrollIntoViewIfNeeded();
   await images.nth(i).evaluate(async image=>{await image.decode();if(image.naturalWidth<=0)throw new Error('Thumbnail failed');});
  }
  await page.evaluate(()=>{document.activeElement?.blur();window.scrollTo({top:0,behavior:'instant'});});
  await page.waitForTimeout(250);
  const file=path.join(destination,'review-overview-1440-loaded.png');
  await page.screenshot({path:file,fullPage:true});
  captures.push({path:path.relative(root,file),sha256:sha(file),viewport:1440,decodedThumbnails:await images.count()});
 }finally{await browser.close();}
 const result={sourceAcceptance:latest.path,sourceHashes:acceptance.sourceHashes,captures};
 fs.writeFileSync(path.join(destination,'review_screenshots.json'),JSON.stringify(result,null,2)+'\n');
 console.log(JSON.stringify(result,null,2));
})().catch(error=>{console.error(error);process.exitCode=1;});
