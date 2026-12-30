const path=require('node:path'),os=require('node:os'),fs=require('node:fs');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../checks'),url=process.env.URL9||'http://127.0.0.1:8789/';
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const log=[],err=[]; 
 try{
  const p=await browser.newPage({viewport:{width:1280,height:800},acceptDownloads:true});
  p.on('pageerror',e=>err.push('error '+e));p.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))err.push([r.status(),r.url()])});
  const check=async(name,fullPage=false)=>{
   const v=await p.evaluate(()=>({w:document.documentElement.scrollWidth-innerWidth,scene:document.querySelector('#scene').value,t:document.querySelector('#teacher').value,name:document.querySelector('#state').textContent,count:document.querySelector('#count').textContent,seed:document.querySelector('#seed').textContent,info:document.querySelector('#labelInfo').textContent})); 
   console.log(name,JSON.stringify(v));if(v.w>1)err.push([name,v.w]);log.push({name,...v});
   await p.screenshot({path:out+'/'+name+'.jpg',fullPage,quality:87})
  };
  const wait=async()=>{await p.waitForFunction(()=>document.querySelector('#state')?.dataset.kind==='ready'&&!document.querySelector('#teacher').disabled,null,{timeout:65000});await p.waitForTimeout(250)};
  await p.goto(url);await wait();await check('studio');
  const click=async(sel,dx=.50,dy=.51)=>{
   const {x,y,width:w,height:h}=await p.locator(sel).boundingBox();
   await p.mouse.click(x+dx*w,y+dy*h);await wait()
  };
  await click('#cloud');await check('pick');
  await p.click('#semToggle .toggle');await wait();await check('classes');
  await p.click('#legend [data-class="151"]');await wait();await check('can');
  await p.click('#isolate');await wait();await check('only');
  await p.setViewportSize({width:385,height:820});await wait();await check('phone',true);
  await p.setViewportSize({width:320,height:650});await wait();await check('tiny',true);
  await p.setViewportSize({width:1280,height:800});await p.selectOption('#teacher','live');await wait();await check('bare');
  assert.equal(await p.locator('#semToggle').isVisible(),false);assert.equal(await p.locator('#semPanel').isVisible(),false);
  await p.selectOption('#teacher','dinov3');await wait();
  await p.selectOption('#scene','garden');await wait();await check('garden');
  await p.click('#semToggle .toggle');await wait();await check('gardencat');
  await p.selectOption('#scene','scan24');await wait();await p.click('#semToggle .toggle');await wait();await check('scan24');
  await p.click('#legend [data-class="9"]');await wait();await check('scan24win');
 }finally{
  fs.writeFileSync(out+'/studio-checks.json',JSON.stringify({log,err},null,2));
  console.log('errors',err);await browser.close()
 }
 if(err.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exitCode=1});
