// Paired GSN transfer + main-thread responsiveness. One link for every request, including workers.
// Run code/perf14.cjs with REVS=13,14 LINKS=0 TRIALS=3 SUFFIX=release.
'use strict';
const path=require('node:path'),fs=require('node:fs'),http=require('node:http'),os=require('node:os');
const {chromium}=require('playwright');
const assert=require('node:assert/strict'),root=path.resolve(__dirname,'..'),out=path.join(root,'metrics'),args=process.env;
const revs=(args.REVS||'13,14').split(',').map(Number),links=(args.LINKS||'0').split(',').map(Number);
const trials=Number(args.TRIALS||3),lag=Number(args.RTT||50),suffix=args.SUFFIX||'final',short=!!args.SHORT;
assert(/^[a-z0-9_-]+$/i.test(suffix));assert(revs.every(x=>[13,14].includes(x)));
const log=out+'/qa12_perf_'+suffix+'.json';
const plan=[
  ['cold','scan97','sam2'],['repeat','scan97','sam2'],
  ['model','scan97','sam1'],['model_return','scan97','sam2'],
  ['big_scene','horse','sam2'],['big_model','horse','dinov3'],['big_model','horse','radio'],['big_return','horse','dinov3'],
  ['big_scene','garden','dinov3'],['big_model','garden','sam1'],['big_return','garden','dinov3'],
  ['scene_return','horse','dinov3'],['scene_return','garden','dinov3'],['big_scene','truck','dinov3'],
  ['big_model','truck','radio'],['big_return','truck','dinov3'],['scene','scan24','dinov3'],['scene','room','dinov3'],
  ['scene','lounge','dinov3'],['scene','bonsai','dinov3'],['scene','scan97','dinov3'],['model_return','scan97','sam2']
];
const tickMs=5,report={start:new Date().toISOString(),revs,links,lag,tickMs,trials,plan:short?plan.slice(0,12):plan,results:[],errors:[]};
function recordSchemas(){
 const names=['index.html','play12.js','boot12.js','decode12.js','time12draw.js','cache12.js','data10/manifest.json'];
 return Object.fromEntries(names.map(k=>[k,require('node:crypto').createHash('sha256').update(fs.readFileSync(path.join(root,'ray',k))).digest('hex')]));
}
function persist(){
  const tmp=log+'.tmp';fs.writeFileSync(tmp,JSON.stringify(report,null,1));fs.renameSync(tmp,log)
}
// The proxy supplies one downstream budget. Dynamic assets share bandwidth and count transferred payload bytes.
// Origin servers are both Python's http.server. Run on separate loopback test ports.
async function linkProxy(rev,mbps){
 const port=Number(args['PORT'+rev]||(rev===12?18712:18713));
 let files=[],requests=0,bytes=0,open=0,prev=performance.now();
 const server=http.createServer((req,res)=>{
  const url=req.url;assert(/^\//.test(url)&&!url.startsWith('//'));
  requests++;open++;
  res.once('close',()=>{open--});
  const headers={};
  for(const k of ['if-none-match','if-modified-since','range','cache-control'])if(req.headers[k])headers[k]=req.headers[k];
  const proxy=http.get({host:'127.0.0.1',port,path:url,headers,agent:false},up=>{
   let parts=[];up.on('data',s=>parts.push(s));
   up.on('end',()=>{
    const data=Buffer.concat(parts);const h={...up.headers};delete h.connection;
    const send=()=>{
     if(res.destroyed)return;
     res.writeHead(up.statusCode,h);
     if(!mbps||data.length===0){bytes+=data.length;res.end(data)}
     else files.push({data,res,start:0})
    };
    if(mbps)setTimeout(send,lag);else send();
   })
  });
  proxy.on('error',e=>{if(!res.destroyed){res.writeHead(502);res.end(e.message)}});
 });
 const tick=setInterval(()=>{
  const now=performance.now(),elapsed=Math.min(now-prev,20);prev=now;
  files=files.filter(x=>!x.res.destroyed);
  const quota=Math.floor(elapsed*125*mbps/(files.length||1));
  files=files.filter(x=>{
   const part=x.data.subarray(x.start,x.start+quota);
   if(part.length){bytes+=part.length;x.res.write(part);x.start+=part.length}
   if(x.start<x.data.length)return true;
   x.res.end();return false
  })
 },tickMs);
 await new Promise(r=>server.listen(0,'127.0.0.1',r));
 return {url:'http://127.0.0.1:'+server.address().port+'/',state:()=>({requests,bytes,open}),close(){clearInterval(tick);server.closeAllConnections();server.close()}}
}
function observe(){
 const $=id=>document.getElementById(id),perf=performance;
 const tasks=[];
 window.addEventListener('pointerup',()=>{const m=window.qa12;if(m?.phase==='orbit')m.released=perf.now()},true);
 new PerformanceObserver(list=>{
   for(const e of list.getEntries())tasks.push([e.startTime,e.duration]);
 }).observe({type:'longtask',buffered:true});
 function start(phase,sc,t,zero=false){
  const begin=zero?0:perf.now();
  const m={begin,phase,sc,t,first:null,ready:null,settled:null,gaps:[],previous:begin};
  window.qa12=m;
  const isReady=()=> $('state')?.dataset.kind==='ready'&&$('teacher')&&!$('teacher').disabled&&
   !$('snapshot')?.disabled&&!$('example')?.disabled&&$('scene')?.value===sc&&$('teacher').value===t&&
   $('modelName')?.textContent===sc+'/'+t+'.ply';
  function raf(){
   if(window.qa12!==m)return;
   const now=perf.now();const dt=now-begin;
   const ok=phase==='click'?isReady()&&!$('save').disabled&&/预测|未确定/.test($('className').innerText):
      phase==='orbit'?m.up!==undefined&&now>m.up+250:isReady();
   if($('state')?.dataset.kind==='error'){m.failed=$('state').innerText;return}
   if(m.first==null&&$('empty')?.hidden)m.first=dt;
   if(ok&&m.ready==null)m.ready=dt;
   const load=phase!=='click'&&phase!=='orbit';
   const actual=$('cloud')?.dataset.render;
   const hasFull=(!load||perf.getEntriesByName('gsn-full').some(e=>e.startTime>begin))&&(!actual||actual==='full');
   if(phase==='orbit'&&m.released&&actual==='full'&&m.afterRelease==null&&
      perf.getEntriesByName('gsn-render-commit').some(e=>e.startTime>=m.released))m.afterRelease=now-m.released;
   if(hasFull&&m.ready!=null&&m.complete==null)m.complete=dt;
   if(m.complete==null||m.previous-begin<m.complete+165)m.gaps.push(now-m.previous);
   m.previous=now;
   if(m.complete!=null&&dt>=m.complete+260){
    m.settled=dt;
    m.loading=$('cloud')?.dataset.loading?JSON.parse($('cloud').dataset.loading):null;
    m.drawMs=Number($('cloud')?.dataset.drawMs)||null;
    m.marks=perf.getEntriesByType('mark').filter(e=>e.startTime>=begin&&e.startTime<now)
      .map(e=>[e.name,e.startTime-begin]);
    m.tasks=tasks.filter(([s,d])=>s+d>begin&&s<begin+m.complete+165).map(([s,d])=>[s-begin,d]);
    return
   }
   requestAnimationFrame(raf)
  }
  requestAnimationFrame(raf)
 }
 window.qaStart=start;
 start('load','scan97','sam2',true)
}
async function trial(browser,rev,trial,mbps){
 const link=await linkProxy(rev,mbps),ctx=await browser.newContext({viewport:{width:1280,height:800}});
 try{
  const p=await ctx.newPage();
  p.setDefaultTimeout(60000);
  p.on('pageerror',e=>{report.errors.push(e.message);console.log(e.message)});
  p.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))report.errors.push([r.status(),r.url()])});
  await p.addInitScript(observe);
  async function measure(phase,sc,t,act){
   const cpu=os.loadavg()[0],before=link.state();
   await act();
   await p.waitForFunction(()=>window.qa12&&(qa12.failed||qa12.settled));
   const r=await p.evaluate(()=>window.qa12);
   assert(!r.failed,r.failed);assert.equal(r.sc,sc);assert.equal(r.t,t);
   const after=link.state();
   const g=r.gaps.slice().sort((a,b)=>a-b),tasks=r.tasks.map(x=>x[1]);
   const mark=k=>r.marks.filter(([n])=>n===k).map(x=>x[1]).at(-1)??null;
   const sample={rev,trial,mbps,phase,sc,t,cpu,loading:r.loading,drawMs:r.drawMs,
       bytes:after.bytes-before.bytes,requests:after.requests-before.requests,activeAtStart:before.open,activeAtEnd:after.open,
       first:phase.includes('model')||phase==='big_return'?null:r.first,
       afterRelease:r.afterRelease??null,complete:r.complete,preview:mark('gsn-preview'),full:mark('gsn-full'),readyMark:mark('gsn-ready'),ready:r.ready,
       maxGap:Math.max(...g),p95Gap:g[Math.ceil(.95*g.length)-1],nFrames:g.length,gaps50:g.filter(x=>x>50).length,
       longCount:tasks.length,longMax:Math.max(...tasks,0),blocking:tasks.reduce((s,x)=>s+x-50,0),tasks:r.tasks,marks:r.marks};
   report.results.push(sample);persist();
   console.log(rev,mbps,trial,phase,sc,t,'ms',Math.round(r.ready),'full',Math.round(sample.full??0),'gap',Math.round(sample.maxGap),'TBT',Math.round(sample.blocking),'MB',(sample.bytes/1e6).toFixed(1));
  }
  for(const [phase,sc,t] of report.plan){
   const go=async()=>{
    if(phase==='cold')return await p.goto(link.url+'?teacher=sam2');
    if(phase==='repeat')return await p.reload();
    await p.evaluate(([phase,sc,t])=>{
      const $=id=>document.getElementById(id);
      const el=$('scene').value===sc?$('teacher'):$('scene'),v=el.id==='scene'?sc:t;
      if(el.disabled||el.value===v)throw new Error('Unexpected switch '+phase+' '+el.value);
      qaStart(phase,sc,t);el.value=v;el.dispatchEvent(new Event('change'));
    },[phase,sc,t])
   };
   await measure(phase,sc,t,go);
   if(!mbps&&['big_scene','cold'].includes(phase)&&!args.NO_INPUT){
    await measure('click',sc,t,async()=>p.evaluate(([sc,t])=>{
      const el=document.getElementById('example');
      qaStart('click',sc,t);el.value='0';el.dispatchEvent(new Event('change'))
    },[sc,t]));
    await p.evaluate(()=>document.getElementById('allCloud').click());
    await p.waitForTimeout(250);
    await measure('orbit',sc,t,async()=>{
      const b=await p.locator('#cloud').boundingBox(),x=b.x+b.width/2,y=b.y+b.height/2;
      await p.mouse.move(x,y);
      await p.evaluate(([sc,t])=>qaStart('orbit',sc,t),[sc,t]);await p.mouse.down();
      await p.mouse.move(x+120,y+30,{steps:24});await p.mouse.up();
      await p.evaluate(()=>{qa12.up=performance.now()})
    });
    await p.evaluate(()=>document.getElementById('reset').click());
    await p.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
    if(rev>=12)await p.waitForFunction(()=>document.getElementById('cloud').dataset.render==='full');
    await p.waitForTimeout(170);
   }
  }
 }finally{await ctx.close();link.close()}
}
(async()=>{
 const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 report.chrome=b.version();report.schemasAtStart=recordSchemas();
 try{
  const resume=Number(args.RESUME_PAIRS||0);
  if(resume){
    const old=JSON.parse(fs.readFileSync(out+'/../logs/partial_perf13.json'));
    for(const k of ['revs','links','trials','plan','chrome','schemasAtStart','errors'])assert.deepEqual(old[k],report[k]);
    assert(links.length===1&&links[0]===0&&revs.length===2&&resume>0&&resume<trials);
    report.results=old.results.filter(x=>x.trial<resume);
    assert.equal(report.results.length,60*resume);
    report.resumed=report.start;report.start=old.start;report.replayedPairedTrial=resume;
  }
  for(const rate of links)for(let j=resume;j<trials;j++)for(const v of (j%2?revs.slice().reverse():revs))await trial(b,v,j,rate);
  report.end=new Date().toISOString();report.schemasAtEnd=recordSchemas();persist();assert.deepEqual(report.errors,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
