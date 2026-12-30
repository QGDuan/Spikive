// A virtual shared link. Same Chrome, same cold/warm profile, one budget for workers and the main frame.
const fs=require('node:fs'),path=require('node:path'),http=require('node:http'),os=require('node:os');
const {chromium}=require('playwright');
const root=path.resolve(__dirname,'..'),link=Number(process.env.MBPS||40),lag=Number(process.env.RTT||50),step=8;
const cnt=Number(process.env.TRIALS||3);
async function bench(browser,rev,trial,out){
 const base=path.resolve(root,'../gsn-v'+rev+'/ray');
 let active=[],bytes=0,calls=0;
 const server=http.createServer((req,res)=>{
  const name=decodeURIComponent(new URL(req.url,'http://localhost').pathname.slice(1))||'index.html';
  const p=path.resolve(base,name);
  if(!p.startsWith(base+path.sep)||!fs.existsSync(p)){res.writeHead(404);res.end();return}
  const type=({js:'text/javascript',html:'text/html',json:'application/json',css:'text/css'})[p.split('.').pop()]||'application/octet-stream';
  calls++;
  const file=fs.readFileSync(p);
  setTimeout(()=>{res.writeHead(200,{'Content-Type':type,'Content-Length':file.length,'Cache-Control':'no-cache'});
    active.push({file,res,i:0})},lag)
 });
 const timer=setInterval(()=>{
  const quota=Math.floor(step*125*link/Math.max(active.length,1));
  active=active.filter(t=>{
   if(t.res.destroyed)return false;
   const a=t.file.subarray(t.i,t.i+quota);bytes+=a.length;t.res.write(a);t.i+=a.length;
   if(t.i>=t.file.length){t.res.end();return false}return true
  })
 },step);
 await new Promise(r=>server.listen(0,'127.0.0.1',r));
 const ctx=await browser.newContext({viewport:{width:1280,height:800}});
 const page=await ctx.newPage();
 page.on('pageerror',e=>console.log(e.message));
 try{
  await page.addInitScript(()=>{
   window.gsnPaint={};
   function step(){
    const el=document.querySelector('#empty'),time=performance.now(),p=window.gsnPaint;
    if(el?.hidden&&!p.first)p.first=time;
    if(document.getElementById('state')?.dataset.kind==='ready'&&!document.querySelector('#teacher')?.disabled){
     p.ready=time;return
    }
    requestAnimationFrame(step)
   }
   requestAnimationFrame(step)
  });
  for(const phase of ['cold','repeat','sam2','return']){
   bytes=0;calls=0;
   if(phase==='cold')await page.goto('http://127.0.0.1:'+server.address().port+'/?teacher=sam1');
   else if(phase==='repeat')await page.reload();
   else await page.evaluate(t=>{
    window.gsnPaint={};const el=document.querySelector('#teacher');
    const a=performance.now();el.value=t;el.dispatchEvent(new Event('change'));
    function step(){if(document.getElementById('state')?.dataset.kind==='ready'&&!el.disabled){window.gsnPaint.ready=performance.now()-a;return}requestAnimationFrame(step)}
    requestAnimationFrame(step)
   },phase==='sam2'?'sam2':'sam1');
   await page.waitForFunction(()=>window.gsnPaint?.ready,null,{timeout:60000});
   const times=await page.evaluate(()=>window.gsnPaint);
   const row={trial,revision:rev,phase,bytes,calls,...times};out.push(row);console.log(row.revision,row.phase,bytes,Math.round(times.first||0),Math.round(times.ready))
  }
 }finally{clearInterval(timer);await ctx.close();server.close()}
}
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 const out=[];
 try{
  for(let i=0;i<cnt;i++)for(const r of (i%2?[11,10]:[10,11]))await bench(browser,r,i,out);
  fs.writeFileSync(root+'/metrics/web11_load.json',JSON.stringify({link,lag,step,out},null,2))
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
