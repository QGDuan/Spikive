'use strict';
// Run an unmodified published Web Worker inside the real Chromium engine.
// The only query information sent to the worker is the selected Gaussian ID.
const fs=require('node:fs'),crypto=require('node:crypto'),path=require('node:path'),os=require('node:os');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),metrics=root+'/metrics',scratch='/dev/shm/gsn14/fresh';
const rev=process.argv[2];
const {ray,port}=require('./paths14.cjs')(rev,process.argv[3]);
const url='http://127.0.0.1:'+port+'/';
const hash=buf=>crypto.createHash('sha256').update(buf).digest('hex');
const lock={plan:'73269b66fc744d03f0b94360f204d0b65b6b90c07c3d49dd94b551d7e339b3d5',rays:'efa3432e372db3ec357f68d3dba8debb714592303ba162366e6ae222facb1115'};
const sensor='decode12.js',bootstrap='boot12.js';
const tag='V'+rev;
const boot=fs.readFileSync(ray+'/'+bootstrap,'utf8'),owner=JSON.parse(boot.slice(12,-1));
function archive(){
 const manifest=JSON.parse(fs.readFileSync(ray+'/data10/manifest.json','utf8'));
 const files={};
 for(const name of [sensor,bootstrap,'data10/manifest.json','cache12.js']){
    files[name]=hash(fs.readFileSync(ray+'/'+name));
 }
 for(const [k,m]of Object.entries(manifest)){
    const a=Buffer.concat(m.parts.map(path=>fs.readFileSync(ray+'/data10/'+path)));
    assert.equal(hash(a),m.sha);assert.equal(m.sha,owner.packs[k].sha);assert.equal(a.length,m.packed);
 }
 return files
}
const baseline=JSON.parse(fs.readFileSync(path.join(root,'../../gsn-v13/ray/boot12.js'),'utf8').slice(12,-1));
for(const [k,m]of Object.entries(baseline.packs)){
   if(!k.endsWith('-syn'))assert.equal(owner.packs[k].sha,m.sha,k);
   else assert.equal(owner.packs[k].featureSha,m.featureSha,k);
}
const start=archive();
assert.equal(hash(JSON.stringify(start)),fs.readFileSync(root+'/logs/V'+rev+'.lock','utf8').trim(),'Need a previously frozen fingerprint');
const raw=fs.readFileSync(metrics+'/fresh14_rays.csv');
assert.equal(hash(raw),lock.rays);assert.equal(hash(fs.readFileSync(metrics+'/fresh14_plan.json')),lock.plan);
const prompts=raw.toString().trim().split('\n').slice(1).map(line=>{
  const [scene,idx,v,i,x,y]=line.split(',');
  return {scene,view:+v,x:+x,y:+y}
});
assert.equal(prompts.length,600);
const report={revision:rev,started:new Date().toISOString(),assets:start,hash:hash(JSON.stringify(start)),lock,replays:[]};
const workers=[...new Set(prompts.map(q=>q.scene))];
async function scenario(browser,scene){
 const ctx=await browser.newContext({serviceWorkers:'block'});
 const page=await ctx.newPage(); const requests=new Set(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 page.on('request',r=>{assert(r.url().startsWith(url)); requests.add(r.url().slice(url.length))});
 await page.goto(url+bootstrap);
 await page.addScriptTag({url:url+bootstrap});
 assert.equal(await page.evaluate(()=>window.BOOT.packs[Object.keys(window.BOOT.packs)[0]].sha),owner.packs[Object.keys(owner.packs)[0]].sha);
 // Keep the tested geometry and match the UI's full-resolution photo index.
 await page.evaluate(worker=>{
  const w=new Worker(worker);
  window.replay=(msg,expected)=>new Promise((res,rej)=>{
    const fail=err=>{clearTimeout(timer);rej(Error(err))};
    const timer=setTimeout(()=>fail('timeout '+expected),60000);
    w.onerror=e=>fail(e.message);
    w.onmessage=({data})=>{
      if(data.type==='error')return fail(data.message);
      if(data.type===expected){clearTimeout(timer);res(data)}
    };
    w.postMessage(msg)
  })
 },sensor);
 for(const teacher of ['sam1','sam2','dinov3','radio']){
   const chosen=prompts.filter(q=>q.scene===scene).map(({view,x,y})=>({view,x,y}));
   const ref=owner.examples[scene][0];
   chosen.push({view:ref.src,x:ref.x,y:ref.y});
   const result=await page.evaluate(async({teacher,scene,chosen})=>{
     const cameras=BOOT.catalog[scene];
     const loaded=await replay({type:teacher==='sam1'?'load':'teacher',scene,teacher,manifest:BOOT.packs,cameras},'loaded');
     if(loaded.teacher!==teacher||loaded.native)throw Error('unexpected teacher');
     const items=[];
     for(const {view,x,y} of chosen){
       const [width,height]=cameras.find(c=>view===c.view).size;
       if(x<0||y<0||x>=width||y>=height)throw Error('out of bounds');
       const seed=loaded.picks[view][y*width+x];
       if(!(seed>=-1&&seed<loaded.n))throw Error('invalid pick');
       const t=performance.now();
       const ans=await replay({type:'click',seed,method:'confirm',multi:false,teacher},'result');
       const elapsed=performance.now()-t;
       if(ans.seed!==seed||ans.teacher!==teacher||(seed>=0&&ans.ids[0]!==seed)||(seed<0&&ans.ids.length))throw Error('seed mismatch');
       const bytes=new Uint8Array(ans.ids.buffer,ans.ids.byteOffset,ans.ids.byteLength);
       const encoded=[];
       for(let i=0;i<bytes.length;i+=24576)encoded.push(btoa(String.fromCharCode(...bytes.subarray(i,i+24576))));
       items.push({x,y,view,seed,n:ans.ids.length,ids:encoded.join(''),ms:ans.ms,pulse:ans.propagateMs,elapsed,waves:ans.waves.length,events:ans.events});
     }
     return {items,n:loaded.n,engine:loaded.engine,synapse:loaded.synapseSha};
   },{teacher,scene,chosen});
   const path0=scene+'_'+teacher,pack=owner.packs[scene+'-'+teacher];
   const data=[];
   for(let i=0;i<result.items.length;i++){
     const out=result.items[i],b=Buffer.from(out.ids,'base64');
     assert.equal(b.length,out.n*4);out.sha=hash(b);delete out.ids;
     if(i+1<result.items.length)data.push(b);
   }
   const control=result.items.pop();
   assert.equal(result.n,pack.n);
   const blk=Buffer.concat(data);fs.writeFileSync(scratch+'/'+tag+'/'+path0+'.bin',blk);
   report.replays.push({scene,teacher,control,feature:pack.featureSha,ply:pack.plySha,result:hash(blk),...result});
   console.log(tag,scene,teacher,result.items.length,'queries verified')
 }
 assert.deepEqual(errors,[]);
 for(const name of Object.keys(start))if(name!=='data10/manifest.json')assert(requests.has(name),name);
 await ctx.close()
}
(async()=>{
 fs.mkdirSync(scratch+'/'+tag,{recursive:true});
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 report.browser=browser.version();
 try{
  for(const scene of workers)await scenario(browser,scene);
  assert.deepEqual(archive(),start);assert.equal(report.replays.length,32);
  report.ended=new Date().toISOString();
  fs.writeFileSync(metrics+'/fresh14_web_'+tag+'.json',JSON.stringify(report,null,1)+'\n');
 }finally{await browser.close()}
})().catch(e=>{console.error(e.stack);process.exitCode=1});
