'use strict';
// Isolated comparison of V11 rendering with and without the asynchronous frontend patch.
// The temporary page observer only reads arrays. Network traffic, semantics and traces are the same.
const {chromium}=require('playwright');
const fs=require('fs'),path=require('path'),assert=require('node:assert/strict');
const dest=path.resolve(__dirname,'../metrics/time12draw.json');
const report={variant:'V11 unchanged decoder',port:[8792,8794],results:[],errors:[]};
function persist(){fs.writeFileSync(dest,JSON.stringify(report,null,2)+'\n')}
async function run(browser,port,trial){
 const patch=port===8794;
 const ctx=await browser.newContext({viewport:{width:1280,height:800},acceptDownloads:true});
 const p=await ctx.newPage();
 p.setDefaultTimeout(16000);
 p.on('pageerror',e=>{console.error(e.stack);report.errors.push(e.message)});
 p.on('console',e=>{if(e.text().includes('worker unavailable'))report.errors.push(e.text())});
 p.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))report.errors.push([port,r.status(),r.url()])});
 await p.addInitScript(()=>{
  window.jobs=[];
  new PerformanceObserver(l=>jobs.push(...l.getEntries().map(x=>[x.startTime,x.duration]))).observe({type:'longtask'});
  window.times=[];
  requestAnimationFrame(function loop(t){times.push(t);requestAnimationFrame(loop)});
 });
 await p.route('**/play11.js',async route=>{
  const response=await route.fetch();
  const src=await response.text();
  const replacement=String.raw`
  window.readback=()=>({frame:frame?Object.values(frame):[],pitch,yaw,zoom,idbuf,raster,
      scene:scene(),teacher:teacher(),w:cloud.width,h:cloud.height,ready:loaded&&!busy,
      done:loaded&&!busy&&!model.preview&&!orbiting&&!!cacheKey&&!!idbuf&&!!photo&&
          (!cloud.dataset.render||cloud.dataset.render==='full')});
  `;
  const marker='})().catch(fail)';
  assert(src.includes(marker));
  await route.fulfill({response,body:src.replace(marker,marker+';'+replacement)});
 });
 async function measure(phase,action){
  let t=0;
  if(phase==='cold')await p.goto('http://127.0.0.1:'+port+'/?scene=horse&teacher=sam2');
  else {
   t=await p.evaluate(()=>performance.now());
   await action();
  }
  if(phase!=='cold')await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
  await p.waitForFunction(()=>window.readback?.().done && document.querySelector('#state').dataset.kind==='ready');
  const end=await p.evaluate(()=>performance.now());
  await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
  const r=await p.evaluate(async ([t,end])=>{
   const d=readback();const {idbuf,raster,...base}=d;
   const sha=async a=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',a))].map(x=>x.toString(16).padStart(2,'0')).join('');
   const marks=performance.getEntriesByType('mark').filter(e=>e.startTime>=t&&e.startTime<=end);
   const mark=n=>(marks.find(e=>e.name===n)?.startTime??NaN)-t;
   const tasks=jobs.filter(([s,d])=>s+d>t&&s<=end);
   const frameTimes=[t,...times.filter(tt=>tt>t&&tt<end),end];
   const gaps=frameTimes.slice(1).map((v,i)=>v-frameTimes[i]);
   return {...base,readyMs:mark('gsn-ready'),fullMs:mark('gsn-full'),observed:end-t,
      maxGap:Math.max(...gaps),longMs:Math.max(0,...tasks.map(([s,d])=>d)),blockingMs:tasks.reduce((x,[s,d])=>x+Math.max(0,d-50),0),
      idSHA:await sha(idbuf),rgbaSHA:await sha(raster),canvasSHA:await sha(document.querySelector('#cloud').getContext('2d').getImageData(0,0,d.w,d.h).data)};
  },[t,end]);
  if(patch){
   const v=report.results.find(x=>!x.patch&&x.trial===trial&&x.phase===phase);
   for(const k of ['w','h','scene','teacher','idSHA','rgbaSHA','canvasSHA'])assert.deepStrictEqual(r[k],v[k],phase+' '+k+' '+r[k]+' != '+v[k]);
  }
  console.log(port,trial,phase,r.scene,r.teacher,'ready',Math.round(r.readyMs),'full',Math.round(r.fullMs),'elapsed',Math.round(r.observed),'maxGap',Math.round(r.maxGap),'blocked',Math.round(r.blockingMs),'ids',r.idSHA.slice(0,8));
  report.results.push({port,patch,trial,phase,...r});persist();
 }
 const change=(sel,s)=>p.evaluate(([sel,s])=>{const a=document.querySelector('#'+sel);a.value=s;a.dispatchEvent(new Event('change'))},[sel,s]);
 const click=sel=>p.evaluate(sel=>document.querySelector('#'+sel).click(),sel);
 try{
  await measure('cold');
  await measure('model',()=>change('teacher','dinov3'));
  await measure('model_return',()=>change('teacher','sam2'));
  await measure('scene',()=>change('scene','scan97'));
  await measure('scene_return',()=>change('scene','horse'));
  if(!trial){
   await measure('degree0',()=>click('shRender'));
   await measure('degree3',()=>click('shRender'));
   await measure('camera',()=>p.evaluate(()=>{const v=document.querySelector('#view');v.selectedIndex=v.selectedIndex===0?1:0;v.dispatchEvent(new Event('change'))}));
   await measure('zoom',()=>click('plus'));
   await measure('orbit',async()=>{
    const box=await p.locator('#cloud').boundingBox();
    const sx=Math.round(box.x+box.width*.5),sy=Math.round(box.y+box.height*.5);
    await p.mouse.move(sx,sy);await p.mouse.down();await p.mouse.move(sx+73,sy+21,{steps:8});await p.mouse.up();
   });
   await measure('home',()=>click('reset'));
   await measure('segment',()=>change('example','0'));
   await measure('isolate',()=>click('isolate'));
   await measure('deisolate',()=>click('isolate'));
   await measure('reset',()=>click('allCloud'));
   if(patch){
    await p.evaluate(()=>{
      const click=k=>document.querySelector(k).click();
      click('#plus');requestAnimationFrame(()=>{click('#minus');click('#minus');click('#plus');click('#plus')});
    });
    await p.waitForFunction(()=>document.querySelector('#cloud').dataset.render==='pending');
    await change('scene','garden');await change('teacher','radio');await change('teacher','sam1');await change('scene','scan97');
    await p.waitForFunction(()=>window.readback?.().done&&readback().scene==='scan97'&&readback().teacher==='sam1');
    const b=await p.locator('#cloud').boundingBox();
    await click('plus');
    await p.waitForFunction(()=>document.querySelector('#cloud').dataset.render==='pending');
    await p.mouse.click(Math.floor(b.x+b.width/2),Math.floor(b.y+b.height/2));
    await p.waitForFunction(()=>window.readback().done&&(document.querySelector('#seed').textContent||document.querySelector('#state').textContent.includes('未命中')));
    const picked=await p.evaluate(()=>{
     const {idbuf,w,h}=readback(),b=document.querySelector('#cloud').getBoundingClientRect();
     const x=Math.floor((Math.floor(b.x+b.width/2)-b.x)*w/b.width),y=Math.floor((Math.floor(b.y+b.height/2)-b.y)*h/b.height);
     let seed=-1,dist=49;
     for(let j=y-6;j<=y+6;j++)for(let i=x-6;i<=x+6;i++){
       const d=(i-x)**2+(j-y)**2;if(d<dist&&idbuf[j*w+i]>=0){dist=d;seed=idbuf[j*w+i]}
     }
     return {seed,actual:document.querySelector('#seed').textContent}
    });
    assert(picked.seed>=0&&picked.actual.endsWith(String(picked.seed)));
    report.queued= picked;
    await click('minus');
    await click('plus');await click('plus');
    const download=p.waitForEvent('download');
    await click('snapshot');const png=await download;
    report.snapshot=png.suggestedFilename();assert(report.snapshot.endsWith('.png'));
   }
  }
 }catch(e){console.log(await p.evaluate(()=>[document.querySelector('#state')?.textContent,document.querySelector('#cloud')?.dataset.render,document.querySelector('#empty')?.textContent]));throw e}
 finally{await ctx.close()}
}
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 try{
  for(let t=0;t<Number(process.env.TRIALS||1);t++)for(const port of [8792,8794])await run(browser,port,t);
  assert.deepEqual(report.errors,[]);report.passed=true;persist();
 }finally{await browser.close()}
})().catch(e=>{console.error(e);report.errors.push(e.message);persist();process.exitCode=1});
