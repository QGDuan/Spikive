// Run the browser worker as shipped. Measure the first and repeated real pick, and a model switch back.
'use strict';
const path=require('path'),os=require('os'),fs=require('fs');
const {chromium}=require('playwright');
const url='http://127.0.0.1:'+(process.env.GSN_PORT||'8791')+'/';
const cams=require('../ray/cameras9.json'),root=path.resolve(__dirname,'..'),T=process.env.W10_TMP||'/dev/shm/gsn10/ray';
const scenes=process.argv.length>2?process.argv.slice(2):Object.keys(cams);
const tasks=JSON.parse(fs.readFileSync(T+'/tasks.json'));
let browser;
(async()=>{
 browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const p=await browser.newPage();
 await p.goto(url+'cameras9.json');
 const stats=[];
 for(const sc of scenes){
  const testNames=['sam1','sam2','sam1','dinov3','radio'];
  const trials=testNames.map(t=>{
   const input=T+'/ids/'+sc+'_'+t;
   const {timing}=JSON.parse(fs.readFileSync(input+(fs.existsSync(input+'_Q.json')?'_Q.json':'_Z.json')));
   const i=timing.reduce((a,v,i)=>v[1]>timing[a][1]?i:a,0);
   return {teacher:t,query:tasks[sc][i]}
  });
  const data=await p.evaluate(async([sc,trials,cameras])=>{
   const manifest=await(await fetch('data10/manifest.json')).json(),worker=new Worker('decode9.js');
   const digest=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',x)),v=>v.toString(16).padStart(2,'0')).join('');
   const stats=[],store={},points=new Set();let cloud=null;
   function send(q,expected){
    return new Promise((resolve,reject)=>{
     worker.onerror=e=>reject(Error(e.message));
     worker.onmessage=({data:d})=>{
      if(d.type==='progress')return;
      if(d.type==='cloud'){cloud=d;return}
      if(d.type==='error')reject(Error(d.message));
      if(d.type===expected)resolve(d)
     };
     worker.postMessage(q)
    })
   }
   for(const {teacher,query:q}of trials){
    let start=performance.now();cloud=null;
    const state=await send({type:stats.length?'teacher':'load',teacher,scene:sc,manifest,cameras},'loaded');
    const total=performance.now()-start;
    if(!cloud||cloud.teacher!==teacher||cloud.xyz.length!==3*state.n)throw Error('point count');
    const width=cameras.find(x=>x.view===q.src).size[0];
    const seed=state.picks[q.src][q.y*width+q.x];
    const times=[],steps=[];let ref,count;
    for(let i=0;i<4;i++){
     const d=await send({type:'click',teacher,seed},'result');
     const hash=await digest(d.ids.buffer);count=d.ids.length;
     if(ref&&ref!==hash)throw Error('result changed for repeated click');
     ref=hash;times.push(d.ms);steps.push(d.propagateMs)
    }
    const reply=await send({type:'features',teacher},'features');
    if(reply.teacher!==teacher||reply.features.length!==32*state.n)throw Error('invalid field');
    const field=await digest(reply.features.buffer),xyz=await digest(cloud.xyz.buffer),snapshot=field+xyz+ref;
    if(store[teacher]&&store[teacher]!==snapshot)throw Error('model changed after switching');
    store[teacher]=snapshot;points.add(xyz);
    stats.push({scene:sc,teacher,engine:state.engine,cached:state.cached,memory:navigator.deviceMemory,load:total,setup:state.setupMs,seed,count,first:times[0],repeat:times.slice(1).sort((a,b)=>a-b)[1],prop:first(steps),xyz,field,ids:ref});
   }
   function first(list){return list[0]}
   if(points.size!==4||new Set(stats.map(q=>q.field)).size!==4)throw Error('independent field check failed');
   worker.terminate();return stats
  },[sc,trials,cams[sc]]);
  stats.push(...data);
  console.log(sc,data.map(q=>[q.teacher,q.engine,+q.cached,q.count,Math.round(q.first),Math.round(q.repeat),Math.round(q.setup)]))
 }
 const csv=[Object.keys(stats[0]),...stats.map(x=>Object.values(x))].map(r=>r.join(',')).join('\n')+'\n';
 fs.writeFileSync(path.join(root,'metrics/w10worker'+(process.argv.length>2?'_subset':'')+'.csv'),csv);
})().catch(e=>{console.error(e);process.exitCode=1}).finally(async()=>{if(browser)await browser.close()});
