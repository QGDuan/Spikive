'use strict';
// W14 runtime, signed positive click, actual surface membership expansion. No expected bitsets passed into Chrome.
const fs=require('fs'),P=require('path'),assert=require('assert/strict'),crypto=require('crypto');
const {chromium}=require('playwright');
const H=P.resolve(__dirname,'..'),url='http://127.0.0.1:8793/',dest=H+'/gold/expanded';
const read=p=>JSON.parse(fs.readFileSync(p)),changed=read(H+'/qa/selection.json').selected;
fs.mkdirSync(dest,{recursive:true});
const requestsFor=tag=>{
 const db=read(H+'/qa/surface/clicks/'+tag+'/done.json'),out=[],active=changed.includes(tag),s=tag.slice(2);
 for(const [panel,g]of Object.entries(active?db.new:db.old))for(const [q,r]of g.points.entries()){
  const z={panel,q,view:r.src,x:r.x,y:r.y};if(panel==='frontier')z.row=g.hits[q];out.push(z)
 }
 const d=H+'/paired/pred/'+(active?'v34':'v33')+'/'+s;
 if(s!=='scan24'&&fs.existsSync(d+'/lock.json')){
  const data=read(d+'/lock.json'),r=read(H+'/paired/rays/'+s+'.json');
  for(const [q,u]of r.entries())if(u.mode!=='sim3')out.push({panel:'legacy',q,view:u.src,x:u.x,y:u.y,row:data.new[q][0]})
 }
 return out
};
async function scene(browser,tag){
 const ctx=await browser.newContext({serviceWorkers:'block'}),p=await ctx.newPage(),errors=[];
 try{
  p.on('pageerror',e=>errors.push(e.message));
  p.on('response',r=>{if(!r.url().endsWith('/favicon.ico')&&(r.status()!==200||r.headers()['x-gsn-release']!=='gsn-v34'))errors.push([r.url(),r.status()])});
  await p.goto(url+'boot12.js');
  for(const file of ['boot12.js','boot33.js','lineage32.js'])await p.addScriptTag({url:url+file});
  const rec=await p.evaluate(async({tag,asks})=>{
   const w=new Worker('dataset29.js'),teacher='sam2',m=GSN29.surfaces[tag],g=GSN29.w14[tag];let cloud;
   const cameras=GSN29.catalog[tag].map(c=>({...c,K:m.intrinsic32?m.intrinsic32.map((k,i)=>k*c.size[i%2]):c.K,trainingSize:m.native?.[c.view]||c.size}));
   function ask(msg,kind){
    return new Promise((resolve,reject)=>{
     const t=setTimeout(()=>reject(Error('timeout')),90000);
     w.onmessage=({data:d})=>{if(d.type==='error')reject(Error(d.message));if(d.type==='cloud')cloud=d;if(d.type===kind){clearTimeout(t);resolve(d)}};
     w.onerror=e=>reject(Error(e.message));w.postMessage(msg)
    })
   }
   const loaded=await ask({type:'load',teacher,scene:tag,manifest:{[tag+'-sam2']:m},network:g,cameras,n0:g.n,parentXYZ:g.xyzSha,xyzSha:g.xyzSha,view14:cameras[0].view},'loaded');
   const link=cloud.lineage32;
   const hash=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
   const rows=[];
   for(const q of asks){
    const cam=cameras.find(c=>c.view===q.view);
    const h='row'in q?q.row:loaded.picks[q.view][q.y*cam.size[0]+q.x];
    const bits=new Uint8Array(Math.ceil(m.n/8));let z={...q,hit:h,seed:-1,ms:0,lit:0};
    if(h>=0){
     const point=Lineage32.point(link,false,m,h,{}),id=point.surface32.parent;
     const prompts=[{id,label:1,point}];
     const a=await ask({type:'click',teacher,prompts:[{id,label:1}],ticket:rows.length},'result');
     const dense=Lineage32.lift(link,a,prompts);
     if(a.ids[0]!==id||a.featureSha!==g.featureSha||a.networkSha!==g.sha||a.graphSha!==g.graphSha)throw Error('wrong network');
     for(const i of dense.ids)bits[i>>>3]|=128>>(i&7);
     Object.assign(z,{seed:id,ms:a.ms,lit:dense.ids.length,forced:dense.corrections.inserted});
    }
    z.sha=await hash(bits);rows.push(z)
   }
   w.terminate();return {tag,net:loaded.networkSha,geometry:cloud.geometrySha,rows}
  },{tag,asks:requestsFor(tag)});
  assert.deepEqual(errors,[]);fs.writeFileSync(dest+'/'+tag+'.json',JSON.stringify(rec));console.log(tag,rec.rows.length)
 }finally{await ctx.close()}
}
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',env:{...process.env,TMPDIR:'/proc/'+process.pid+'/cwd/work'},args:['--disable-gpu','--disable-background-networking','--no-first-run']});
 try{for(const s of fs.readFileSync(H+'/code/targets.txt','utf8').trim().split('\n'))await scene(browser,'d_'+s)}
 finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
