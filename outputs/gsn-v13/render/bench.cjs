'use strict';
const fs=require('node:fs'),path=require('node:path'),wt=require('node:worker_threads'),assert=require('node:assert/strict');
const {scene,pose,sha,ray,cfg,example}=require('./scene.cjs');
const T=process.env.T13;
const hv=Number(process.env.HC||16),mem=Number(process.env.MEM||8);
const file='time12draw.js';
const worker=d=>new wt.Worker(path.resolve(__dirname,'nodeworker.cjs'),{workerData:{file:path.join(d,file),hc:hv,mem,noNested:!!process.env.NONESTED}});
const report={start:new Date().toISOString(),version:process.version,threads:hv,mem,noNested:!!process.env.NONESTED,
    workers:[ray,T+'/new'].map(folder=>Object.fromEntries([file,'w10splat.js','play12.js','decode12.js'].map(name=>[name,sha(fs.readFileSync(path.join(folder,name)))]))),records:[]};
let posted=0;
function request(w,data){
 const start=performance.now();
 const finished=new Promise((ok,bad)=>{w.once('message',r=>{
    r.elapsed=performance.now()-start; if(!r.error)ok(r);else bad(Error(r.error))
 })});
 w.postMessage(data);return finished
}
const wrk=[worker(ray),worker(T+'/new')];
wrk[1].postMessage({start:true});
let serial=0,seq=0;
async function check(sc,t,views){
 const b=scene(sc,t);serial++;
 const viewsN=views.length;
 for(let no=0;no<viewsN;no++){
  const opt=views[no],{w,h,yaw,pitch,size,focal,dx0,dy0,frame}=pose(b,...opt);
  const {model,vertices,axes,camera}=b;
  let ids=null;
  if(opt[8]){
   // Deterministic random subset for the isolated-view route.
   ids=Int32Array.from({length:Math.min(opt[8],vertices.length/3)},(_,j)=> Math.floor(j*model.opacity.length/opt[8]))
  }
  const job={serial,seq:++seq,w,h,yaw,pitch,size,focal,dx0,dy0,frame,ids,isolated:!!ids,shOn:opt[9]!==false,
       bind:no?null:{model:{sh:model.sh,opacity:model.opacity},vertices,axes,camera}};
  const rec={sc,t,view:b.view,shape:[w,h],yaw,pitch,size,zoom:opt[5]||1,sh:job.shOn,n:vertices.length/3,iso:ids?.length||0,
      order:seq%2?[0,1]:[1,0]};
  const buffers=[];
  for(const k of rec.order){
   const cpu=process.cpuUsage();
   const r=await request(wrk[k],job);
   const dt=process.cpuUsage(cpu);
   if(k===1){rec.lanes=1+r.childJobs-posted;posted=r.childJobs}
   assert.equal(r.seq,seq);assert.equal(r.raster.length,w*h*4);assert.equal(r.idbuf.length,w*h);
   rec[k?'new':'old']={wall:r.elapsed,draw:r.drawMs,cpu_ms:(dt.user+dt.system)/1000,sha:sha(r.raster),ids:sha(r.idbuf)};
   buffers[k]=r
  }
  const equal=rec.old.ids===rec.new.ids&&rec.old.sha===rec.new.sha;
  if(!equal){
    for(const name of ['raster','idbuf']){
      const x=buffers[0][name],y=buffers[1][name];let diff=0,idx=-1;
      for(let i=0;i<x.length;i++)if(x[i]!==y[i]){if(idx<0)idx=i;diff++}
      console.log(name,diff,idx,x[idx],y[idx]);
    }
  }
  console.log(sc,t,w,h,yaw,size,job.shOn?'SH3':'SH0',ids?.length||0,[rec.old.wall,rec.new.wall].map(Math.round),[rec.old.draw,rec.new.draw].map(Math.round),equal);
  assert(equal);report.records.push(rec);
  if(process.env.SAVE)fs.writeFileSync(process.env.SAVE,JSON.stringify(report,null,1));
 }
}
const views=process.env.MOBILE?[[653,523,0,0,3,1],[653,523,.39,-.3,3,1.45],[652,531,.12,-.19,5,1.2],[541,355,-.22,.2,3,.8,0,0,null,false],[620,457,-.32,.2,3,1.1,0,0,300]]:[[],[952,630,.39,-.3,3,1.45],[952,630,.1,.1,5,1.2],[637,411,-.22,.2,3,.8,0,0,null,false],[952,630,-.32,.2,3,.8,0,0,18000]];
(async()=>{try{
 for(const sc of (process.env.SCENES||'horse garden truck scan97 room').split(' ')){
  for(const t of (process.env.TEACHERS||'sam2').split(' ')){
   await check(sc,t,views.slice(0,Number(process.env.CASES||views.length)));
  }
 }
report.end=new Date().toISOString();
 report.peakMiB=process.resourceUsage().maxRSS/1024;
 if(process.env.SAVE)fs.writeFileSync(process.env.SAVE,JSON.stringify(report,null,1))
}finally{await Promise.all(wrk.map(w=>w.terminate()))}})().catch(e=>{console.error(e);process.exitCode=1})
