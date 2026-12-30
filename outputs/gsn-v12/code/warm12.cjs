'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),os=require('node:os');
const {chromium}=require('playwright');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const url=process.argv[2]||'http://127.0.0.1:8793/',p=await browser.newPage({viewport:{width:1280,height:800}}),issues=[],download=[];
 p.on('pageerror',e=>issues.push(e.message));
 p.on('request',r=>{if(r.url().includes('/data10/'))download.push(r.url())});
 const ready=()=>p.waitForFunction(()=>document.getElementById('state').dataset.kind==='ready'&&document.getElementById('cloud').dataset.render==='full');
 const idle=()=>p.waitForFunction(()=>document.getElementById('meter12').hidden);
 try{
  await p.goto(url);await ready();
  await p.click('#storage12');await p.click('#all12');await p.click('#cancel12');await idle();
  const stopped=await p.innerText('#storageNote12');assert(stopped.includes('取消'));
  await p.click('#local12');await idle();const current=await p.innerText('#storageNote12');assert(current.includes('已缓存'),current);
  await p.click('#all12');await idle();const all=await p.innerText('#storageNote12');assert(all.includes('已缓存'),all);
  await p.click('#all12');await idle();const again=await p.innerText('#storageNote12');assert(again.includes('0.0 MB'),again);
  const saved=await p.evaluate(async()=>{
   const store=await caches.open('gsn-assets-10');
   const elements=[...new Set(Object.values(BOOT.packs).flatMap(d=>d.parts))];
   for(const f of elements)if(!await store.match('data10/'+f))throw Error(f);
   return elements.length
  });
  const count=download.length;
  const ts=performance.now();await p.selectOption('#scene','truck');await ready();
  const scene_ms=performance.now()-ts;
  const t=performance.now();await p.selectOption('#teacher','radio');await ready();
  const model_ms=performance.now()-t;
  const same=download.length-count;
  assert.equal(same,0);assert.equal(issues.length,0);
  const meta={stopped,current,all,again,saved,scene_ms,model_ms,uncached_requests:same,issues};
  console.log(meta);fs.writeFileSync(path.join(__dirname,'../metrics/cache12.json'),JSON.stringify(meta,null,2))
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
