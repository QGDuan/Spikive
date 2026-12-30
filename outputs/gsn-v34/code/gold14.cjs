'use strict';
// On the fixed loopback service ask the released worker to pick the pre-registered V14 SAM2 pixels.
// Do not send expected seeds, labels, scores or 3D answers into the page.
const fs=require('fs'),P=require('path'),assert=require('node:assert/strict'),crypto=require('crypto');
const {chromium}=require('playwright');
const H=P.resolve(__dirname,'..'),O=P.dirname(H),W=O+'/gsn-v14',M=W+'/fresh/metrics',target=process.env.W14_BROWSER_TARGET||H+'/gold',url='http://127.0.0.1:8793/';
const json=p=>JSON.parse(fs.readFileSync(p)),hash=b=>crypto.createHash('sha256').update(b).digest('hex');
const trial=process.env.W14_NEW;
if(trial)assert(process.env.W14_BROWSER_TARGET && !fs.existsSync(target+'/proof.json'));
const fresh=trial?json(trial+'/learned.json'):null;
const archive=json(M+'/fresh14_web_V14.json'),old=json(W+'/fresh/archive/index.json')['14'];
for(const [k,h]of Object.entries(archive.assets))assert.equal(h,hash(fs.readFileSync(W+'/ray/'+k)));
for(const [k,[h]]of Object.entries(old))assert.equal(h,hash(fs.readFileSync(W+'/ray/'+k)));
const raw=fs.readFileSync(M+'/fresh14_rays.csv');
assert.equal(hash(raw),archive.lock.rays);assert.equal(hash(fs.readFileSync(M+'/fresh14_plan.json')),archive.lock.plan);
const plan=raw.toString().trim().split(/\r?\n/).slice(1).map(v=>{let [scene,idx,view,draw,x,y]=v.split(',');return{scene,view:+view,x:+x,y:+y}});
assert.equal(plan.length,600);fs.mkdirSync(target,{recursive:true});
async function evaluate(browser,prev){
 const scene=prev.scene,teacher='sam2',path=target+'/'+scene;
 const ctx=await browser.newContext({serviceWorkers:'block'}),page=await ctx.newPage(),errors=[];
 const loaded=new Set(),substituted=[];
 const key=scene+'-sam2-syn',pack=fresh?.[key];
 if(trial){
  assert(pack&&pack.teacher==='sam2');
  assert.equal(hash(Buffer.concat(pack.parts.map(p=>fs.readFileSync(trial+'/data10/'+p)))),pack.sha);
  await ctx.route('**/data10/*-sam2-syn-*.bin',async route=>{
   const name=P.basename(new URL(route.request().url()).pathname);
   if(!pack.parts.includes(name)){errors.push(['untrained pack',name]);return route.abort()}
   substituted.push(name);
   await route.fulfill({status:200,body:fs.readFileSync(trial+'/data10/'+name),headers:{'content-type':'application/octet-stream','x-w14-origin':'private-fit'}})
  });
 }
 page.on('response',r=>{let k=r.url().slice(url.length);loaded.add(k);if(k!=='favicon.ico'&&(r.status()!==200||(r.headers()['x-gsn-release']!=='gsn-v34'&&r.headers()['x-w14-origin']!=='private-fit')))errors.push([k,r.status()])});
 page.on('pageerror',e=>errors.push(e.message));
 try{
  await page.goto(url+'boot12.js');await page.addScriptTag({url:url+'boot12.js'});
  if(trial)await page.evaluate(({key,pack})=>{BOOT.packs[key]=pack},{key,pack});
  const chosen=plan.filter(x=>x.scene===scene).map(({view,x,y})=>({view,x,y}));
  const result=await page.evaluate(async({scene,teacher,chosen})=>{
   const w=new Worker('worker29.js');
   function send(msg,expected){
    return new Promise((resolve,reject)=>{
     const t=setTimeout(()=>reject(Error('timeout '+expected)),60000);
     w.onmessage=({data})=>{if(data.type==='error')reject(Error(data.message));if(data.type===expected){clearTimeout(t);resolve(data)}};
     w.onerror=e=>reject(Error(e.message));w.postMessage(msg);
    })
   }
   const cameras=BOOT.catalog[scene];
   const m=await send({type:'load',scene,teacher,cameras,manifest:BOOT.packs},'loaded');
   const items=[];if(m.teacher!=='sam2')throw Error('teacher mismatch');
   for(const {view,x,y}of chosen){
    const [width,height]=cameras.find(r=>r.view===view).size;
    if(x<0||x>=width||y<0||y>=height)throw Error('bad source pixel');
    const seed=m.picks[view][y*width+x],start=performance.now();
    const r=await send({type:'click',seed,teacher,prompts:[{id:seed,label:1}],ticket:items.length},'result');
    const elapsed=performance.now()-start;
    const bytes=new Uint8Array(r.ids.buffer,r.ids.byteOffset,r.ids.byteLength),parts=[];
    for(let i=0;i<bytes.length;i+=24576)parts.push(btoa(String.fromCharCode(...bytes.subarray(i,i+24576))));
    items.push({seed,view,x,y,ms:r.ms,elapsed,n:r.ids.length,waves:r.waves.length,events:r.events,b64:parts.join('')});
   }
   w.terminate();return {scene,teacher,n:m.n,synapse:m.synapseSha,engine:m.engine,timing:m.timing,items};
  },{scene,teacher,chosen});
  assert.equal(result.n,prev.n);assert.equal(result.synapse,trial?pack.sha:prev.synapse);if(trial){assert.deepEqual([...new Set(substituted)].sort(),pack.parts.slice().sort());result.trainedParts=substituted}assert.equal(prev.items.length,chosen.length);
  const chunks=[];
  for(let i=0;i<result.items.length;i++){
   const r=result.items[i],q=prev.items[i],b=Buffer.from(r.b64,'base64');delete r.b64;
   assert.equal(b.length,r.n*4);r.sha=hash(b);chunks.push(b);
   r.pickMatch=r.seed===q.seed;r.orderMatch=r.sha===q.sha;r.countMatch=r.n===q.n;r.wavesMatch=r.waves===q.waves;
   r.eventMatch=Object.keys(q.events).every(k=>q.events[k]===r.events[k]);
   assert.deepEqual([r.view,r.x,r.y],[q.view,q.x,q.y])
  }
  const all=Buffer.concat(chunks);result.sha=hash(all);result.same=result.sha===prev.result;
  fs.writeFileSync(path+'.ids',all);result.files=[...loaded];result.errors=errors;
  assert(loaded.has('worker29.js'));assert.deepEqual(errors,[]);
  fs.writeFileSync(path+'.json',JSON.stringify(result));console.log(scene,result.items.length,result.same,result.engine,result.items.filter(r=>r.eventMatch).length)
 }finally{await ctx.close()}
}
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',env:{...process.env,TMPDIR:'/proc/'+process.pid+'/cwd/work'},args:['--disable-gpu','--disable-background-networking','--no-first-run']});
 const all=archive.replays.filter(r=>r.teacher==='sam2');assert.equal(all.length,8);
 try{
  for(const r of all)await evaluate(browser,r);
  fs.writeFileSync(target+'/proof.json',JSON.stringify({origin:url,release:trial?'gsn-v34-test-SAM2-W14-retrained':'gsn-v34',chrome:browser.version(),archive:hash(fs.readFileSync(M+'/fresh14_web_V14.json')),assets:Object.keys(old).length,registered:archive.lock,teacher:'sam2'}))
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
