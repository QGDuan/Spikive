'use strict';
const path=require('node:path'),fs=require('node:fs'),http=require('node:http'),os=require('node:os'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const mode=process.argv[2]||'base',port=Number(process.argv[3]||18831),rounds=Number(process.argv[4]||1),name=process.argv[5]||mode;
const base=path.join(__dirname,'../../gsn-v13/ray'),d=mode==='base'?base:process.env.R+'/'+mode;
const mime={'.html':'text/html','.css':'text/css','.bin':'application/octet-stream','.js':'text/javascript','.json':'application/json'};
const funcs=['switchView','paint','redrawPhoto','reset12','setCamera','pose','fit','getFrame12','moving13','drawSplats','plot','clear','resetReadout','modelInfo','bind','setResult','answer','describe'];
const probe=process.env.PROBE==='1',hashes=process.env.HASHES!=='0';
function patch(s){
 const hook=String.raw`
 window.measurements=[];
 const msAdd=(n,s,e)=>{if(e-s>=.3)window.measurements.push([n,s,e-s])};
 function track(fn,n){return function(...a){let s=performance.now();try{return fn.apply(this,a)}finally{msAdd(n,s,performance.now())}}}
 const orig=Worker.prototype.postMessage;
 Worker.prototype.postMessage=function(...a){let s=performance.now();try{return orig.apply(this,a)}finally{msAdd('post '+(a[0].type|| (a[0].bind?'render':a[0].motion?'motion':'other')),s,performance.now())}};
 `+funcs.map(f=>f+'=track('+f+', "'+f+'");').join('\n');
 const original=process.env.RAW==='1'?'raster':'cctx.getImageData(0,0,cloud.width,cloud.height).data';
 const inspector=`window.__read14=async()=>{
 const hash=async v=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',v)),x=>x.toString(16).padStart(2,'0')).join('');
 return [await hash(${original}),await hash(idbuf),result?await hash(result.ids):null,result?.seed,selected,semanticClass,result?.waves.length,JSON.stringify(gate11),result?.events]
 }`;
 return s.replace('const $=id=>document.getElementById(id);','const $=id=>document.getElementById(id);'+(probe?hook:'')+inspector+'\n');
}
const httpServer=http.createServer((q,r)=>{
 try{
 const relative=new URL(q.url,'http://127.0.0.1').pathname.slice(1)||'index.html';
 assert(!relative.includes('..')&&!relative.startsWith('/'));
 const file=path.join(d,relative);
 if(!fs.statSync(file).isFile())throw Error('file');
 const js=relative==='play12.js',data=js?Buffer.from(patch(fs.readFileSync(file,'utf8'))):null;
 r.writeHead(200,{'Content-Type':mime[path.extname(relative)],'Content-Length':data?data.length:fs.statSync(file).size,'Cache-Control':relative.endsWith('.bin')?'public,max-age=31536000,immutable':'no-cache'});
 if(data)r.end(data);else fs.createReadStream(file).pipe(r)
 }catch(e){r.writeHead(404);r.end()}
});
async function run(b,scene,trial,keep,results){
 const page=await b.newPage({viewport:{width:1280,height:800}});
 const errors=[];
 page.on('pageerror',e=>{errors.push(e.message);console.log('err',e.message)});
 page.on('console',msg=>{if(msg.type()==='warning')console.log('warn',msg.text())});
 await page.addInitScript(()=>{
  const $=id=>document.getElementById(id);
  const frames=window.raf14=[],tasks=window.tasks14=[];
  const frame=()=>{frames.push(performance.now());requestAnimationFrame(frame)};
  new PerformanceObserver(list=>list.getEntries().forEach(e=>tasks.push([e.startTime,e.duration]))).observe({type:'longtask',buffered:true});
  requestAnimationFrame(frame);
  window.qa14=(teacher,keep)=>{
   const m=window.obs14={start:performance.now(),teacher,keep};
   const ready=()=>{const t=performance.now();
    if($('state').dataset.kind==='error'){m.failed=$('state').innerText;return}
    const ok=$('teacher').value===teacher&&$('state').dataset.kind==='ready'&&!$('snapshot').disabled&&!$('example').disabled&&(!keep||!$('save').disabled&&/预测|未确定/.test($('className').innerText));
    if(ok&&m.ready==null)m.ready=t-m.start;
    if(m.ready!=null&&$('cloud').dataset.render==='full'&&performance.getEntriesByName('gsn-full').some(e=>e.startTime>=m.start)){
     if(m.done==null)m.done=t-m.start;
     if(t-m.start>=m.done+110){m.finished=true;return}
    }
    requestAnimationFrame(ready)
   };
   const box=$('teacher');
   box.value=teacher;box.dispatchEvent(new Event('change'));requestAnimationFrame(ready)
  };
 });
 await page.goto('http://127.0.0.1:'+port+'/?scene='+scene+'&teacher=sam2'+(keep?'&idx=0':''));
 await page.waitForFunction(keep=>document.querySelector('#state').dataset.kind==='ready'&&document.querySelector('#cloud').dataset.render==='full'&&(!keep||!document.querySelector('#save').disabled),keep);
 for(const t of (process.env.PLAN||'dinov3,radio,dinov3,sam1,sam2,sam1').split(',')){
  await page.evaluate(([who,k])=>qa14(who,k),[t,keep]);
  await page.waitForFunction(()=>obs14.finished||obs14.failed);
  const details=await page.evaluate(async hash=>{
   const m=obs14,x=$=>document.getElementById($),ms=n=>performance.getEntriesByName(n).filter(x=>x.startTime>=m.start).map(e=>e.startTime-m.start).at(-1);
   if(m.failed)throw Error(m.failed);
   const time=t=>t>=m.start&&t<=m.start+m.done+80,frames=[m.start,...raf14.filter(time)],gaps=frames.slice(1).map((v,i)=>v-frames[i]);
   return {...m,full:ms('gsn-full'),load:JSON.parse(x('cloud').dataset.loading),gap:Math.max(...gaps),
    render:x('cloud').dataset.drawMs,long:tasks14.filter(x=>time(x[0])),measurements:window.measurements?.filter(x=>time(x[1])).map(([name,start,d])=>[name,start-m.start,d]),hash:hash?await window.__read14():null};
  },hashes);
  results.push({...details,scene,trial,mode});
  console.log(scene,trial,keep,t,details.load.hit?'hit':'miss',Math.round(details.done),Math.round(details.gap),details.long.length,Math.round(details.load.total));
  fs.writeFileSync('metrics/'+name+'.json',JSON.stringify(results,null,1))
 }
 assert.deepEqual(errors,[]);
 await page.close()
}
(async()=>{
 await new Promise(resolve=>httpServer.listen(port,'127.0.0.1',resolve));
 let b;
 try{
 b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 const results=[];
 for(let i=0;i<rounds;i++)for(const scene of (process.env.SCENES||'horse,garden,truck').split(','))for(const keep of (process.env.KEEP||'0,1').split(',').map(Number))await run(b,scene,i,!!keep,results);
 }finally{await b?.close();httpServer.closeAllConnections();httpServer.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
