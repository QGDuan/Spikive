const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=path.join(__dirname,'..'),dir=root+'/checks/',ray='http://127.0.0.1:8773/',site='http://127.0.0.1:8772/';
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run']});
 const log=[];
 try{
  const p=await browser.newPage({viewport:{width:1360,height:890}});
  p.on('pageerror',e=>log.push('error '+e));p.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))log.push([r.status(),r.url()])});
  const check=async name=>{
   const w=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth);if(w>1)log.push([name,w]);
   await p.screenshot({path:dir+name+'.jpg',quality:85})
  }
  await p.goto(ray+'semantic.html');const wait=async()=>p.waitForFunction(()=>document.querySelector('#timing')?.textContent.includes('ms'));
  await wait();await check('semantic');
  const scenes=await p.locator('#scene option').evaluateAll(el=>el.map(t=>t.value));assert.equal(scenes.length,8);
  for(const teacher of ['sam2','sam1','radio','dinov3']){
   await p.selectOption('#teacher',teacher);await wait();
   for(const s of scenes.slice().reverse()){
    await p.selectOption('#scene',s);await wait();
    assert.equal(await p.locator('#more canvas').count(),s==='scan97'?3:1);
    await p.locator('#image').click({position:{x:80,y:89}});await p.click('#toggle');await p.locator('#image').click({position:{x:151,y:116}});
    assert.match(await p.innerText('#similarity'),/差值/);
    await p.click('#reset');await p.locator('#more button').last().click();assert(!String(await p.innerText('#similarity')).includes('NaN'));
   }
  }
  console.log('semantic 32 checks');
  for(const width of [375,320]){await p.setViewportSize({width,height:820});await check('semantic'+width)}
  await p.setViewportSize({width:1360,height:890});
  const target=new URL(await p.locator('#send').evaluate(e=>e.href));
  await p.click('#send');await p.waitForFunction(()=>document.querySelector('#seed')?.textContent.includes('种子'));
  const str=await p.innerText('#seed');for(const k of ['view','x','y'])assert(str.includes(target.searchParams.get(k)));
  await p.selectOption('#method','cascade');await p.waitForFunction(()=>document.querySelector('#seed')?.textContent.includes('种子')&&!document.querySelector('#method').disabled);
  await check('live');for(const width of [375,320]){await p.setViewportSize({width,height:820});await check('live'+width)}
  await p.setViewportSize({width:1360,height:880});await p.goto(site+'v5/recovery.html');await p.waitForFunction(()=>window.snapshots&&window.ablations&&document.querySelector('script[src="recovery.js"]'));await p.waitForLoadState('networkidle');await check('legacy');
  await p.goto(site+'v8/');await p.waitForLoadState('networkidle');await check('report');await p.goto(site);await p.waitForLoadState('networkidle');await check('studio');
  console.log(JSON.stringify(log));assert(!log.length)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
