const path=require('node:path'),os=require('node:os'),fs=require('node:fs');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../checks'),url=process.env.URL10||'http://127.0.0.1:8791/';
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const log=[],err=[];
 try{
  const p=await browser.newPage({viewport:{width:1350,height:835},acceptDownloads:true});
  p.on('pageerror',e=>{err.push('error '+String(e));console.log('error',e.message,e.stack)});
  p.on('console',m=>{if(['error','warning'].includes(m.type()))console.log(m.text().slice(0,240))})
  p.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))err.push([r.status(),r.url()])});
  const check=async(name,fullPage=false)=>{
   const v=await p.evaluate(()=>({w:document.documentElement.scrollWidth-innerWidth,scene:document.querySelector('#scene').value,t:document.querySelector('#teacher').value,
     marks:performance.getEntriesByType('mark').map(m=>[m.name,Math.round(m.startTime)]).slice(-3),values:['state','count','ms','pulseMs','rate','className','semMs','ranking','trace','shInfo'].map(k=>document.getElementById(k).innerText)}));
   console.log(name,JSON.stringify(v));if(v.w>1)err.push([name,v.w]);log.push({name,...v});
   await p.screenshot({path:out+'/'+name+'.jpg',fullPage,quality:90})
  };
  const wait=async()=>{
   await p.waitForFunction(()=>['ready','error'].includes(document.getElementById('state')?.dataset.kind),null,{timeout:50000});
   if(await p.locator('#state').getAttribute('data-kind')==='error')throw Error(await p.innerText('#state'));
  };
  await p.goto(url+"?teacher=sam1");await wait();await check('studio');
  await p.selectOption('#example','0');await wait();await check('pick');
  await p.selectOption('#degree','1');await p.click('#shRender');await check('degree1');await p.click('#shRender');
  for(const t of ['sam2','dinov3','radio']){
   await p.selectOption('#teacher',t);await wait();
   if(t==='radio')await p.waitForFunction(()=>document.querySelector('#className').innerText!=='读取三维特征',null,{timeout:18000});
   await check(t)
  }
  await p.click('#isolate');await check('only');
  await p.setViewportSize({width:390,height:844});await check('mobile',true);
  fs.writeFileSync(out+'/studio.json',JSON.stringify({err,log},null,1));assert.deepEqual(err,[])
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
