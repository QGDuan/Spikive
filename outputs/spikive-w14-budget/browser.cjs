'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
const {chromium}=require('playwright');
const port=Number(process.argv[2]);A.ok([8793,18704].includes(port));
const base='http://127.0.0.1:'+port+'/',dir=__dirname;
const sha=v=>crypto.createHash('sha256').update(v).digest('hex');
const manifest=sha(fs.readFileSync(dir+'/../gsn-v02-budget-release/release.json'));
const versions=['v0.0','v0.1','v0.2','v0.3'];
const ref=r=>require('./play/'+r.scene+'.'+r.training.basis+'.'+r.training.round+'.json').result.filter(x=>x.version===r.decoder);
const folder=dir+'/work';fs.mkdirSync(folder,{recursive:true});
const report={port,manifest,errors:[],tests:[],pass:false};
process.chdir(dir);
const root=dir+'/browser-'+port;
const idHash=arr=>sha(Buffer.from(Uint32Array.from(arr).buffer));
async function main(){
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',env:{...process.env,TMPDIR:'/proc/'+process.pid+'/cwd/work'},args:['--disable-gpu','--disable-background-networking','--no-first-run']});
 const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});page.setDefaultTimeout(32000);
 const p=page;
 p.on('pageerror',e=>{console.log('pageerror',e.message);report.errors.push(e.message)});
 p.on('response',r=>{if(r.status()>=400)report.errors.push(r.status()+' '+r.url());});
 const shot=async name=>p.screenshot({path:root+'-'+name+'.jpg',type:'jpeg',quality:91});
 async function ready(n=1){
  await p.waitForFunction(n=>{
    const $=k=>document.getElementById(k);
    return $('cloud').dataset.render==='full'&&!$('view').disabled&&$('state').dataset.kind==='ready'&&
      (!n||(!$('record28').disabled&&$('rows29').childElementCount===n))&&
      ($('semBox').hidden||!$('name18').checked||$('className').textContent.startsWith('预测')||$('className').textContent==='类别未确定'||!n)
  },n)
 }
 async function state(){
  return p.evaluate(()=>Object.fromEntries('scene teacher decoder28 raySummary01 rayDetails01 pulseStatus wave wave-count state className count issue28 record28 trace seed'.split(' ').map(k=>{
    const el=document.getElementById(k);return [k,[el?.value,el?.textContent?.slice(0,96),!!el?.disabled,!!el?.hidden]]
  })))
 }
 async function record(n=1){
  await ready(n);
  await p.click('#last');
  const [down]=await Promise.all([p.waitForEvent('download'),p.click('#record28')]);
  const r=JSON.parse(fs.readFileSync(await down.path()));await down.delete();
  A.equal(r.result.sha,idHash(r.result.ids));A.equal(r.prompts.length,n);
  A.equal(r.result.waves.at(-1),r.result.ids.length);
  A.equal(+(await p.getAttribute('#wave','max')),r.result.waves.length-1);
  A.ok(versions.includes(r.decoder));A.equal(r.training.round,'matched');
  A.equal(r.result.ray,undefined); A.equal(r.rays,undefined);
  A.equal(r.training.frozenSynapses,r.decoder==='v0.0');
  A.equal(r.training.attention,r.decoder==='v0.3');A.equal(r.training.maskLoss,false);A.equal(r.training.mlp,['v0.2','v0.3'].includes(r.decoder));
  A.equal(r.training.baseline,r.decoder==='v0.0'&&r.training.basis==='w14'&&r.training.round==='matched');
  A.equal(r.training.maskGraph,r.training.basis==='w14');
  if(n===1){
    const truth=ref(r).find(x=>x.seed===r.prompts[0].id);
    if(truth){
       A.equal(r.result.sha,truth.sha); A.equal(r.weightsSha,truth.model);A.equal(r.result.waves.length,truth.waves);
       A.equal(r.training.steps,truth.steps); A.deepEqual(r.result.ids.length,truth.count);
       report.tests.push({scene:r.scene,version:r.decoder,seed:truth.seed,sha:r.result.sha,training:r.training,ms:r.result.ms,semantic:await p.textContent('#className')})
    }
  }
  return r
 }
 async function go(s,v,x,y,d='v0.0',query=''){
   const url=base+'?scene='+s+'&teacher=sam2&decoder='+d+'&view='+v+'&x='+x+'&y='+y+query;
   const http=await p.goto(url);A.equal(http.headers()['x-gsn-release'],'gsn-v02-budget-release');
   console.log('Load',s,d,query);
   return record()
 }
 try{
   const a=await go('scan97',29,298,347);
   A.equal(a.prompts[0].id,168596);A.equal(a.training.round,'matched');
   A.deepEqual(await p.locator('#decoder28 option').evaluateAll(nodes=>nodes.map(x=>x.value)),versions);
   A.deepEqual(await p.locator('#basis02 option').evaluateAll(nodes=>nodes.map(x=>x.value)),['w14','clean']);
   for(const key of versions.slice(1)){
      await p.selectOption('#decoder28',key);
      const r=await record();A.equal(r.decoder,key);A.deepEqual(a.prompts,r.prompts);
      A.equal(r.featureSha,a.featureSha);A.equal(r.training.initialGraph,a.training.initialGraph);A.equal(r.training.steps,a.training.steps)
   }
   await p.locator('#conditions02').scrollIntoViewIfNeeded();await shot('scan');
   await p.click('#large28');await p.waitForSelector('#orb14[open]');A.ok((await p.locator('#edgeList28>button').count())>0);await p.click('#close14');
   A.equal(await p.locator('#iterations02').count(),0);
   A.ok(!new URL(p.url()).searchParams.has('steps'));
   await p.setViewportSize({width:390,height:844});
   await p.locator('#conditions02').scrollIntoViewIfNeeded();await shot('mobile');
   A.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1));
   await p.setViewportSize({width:1440,height:900});
   const b=await go('d_scan24',17,444,248,'v0.1','&steps=2000');
   A.ok(!new URL(p.url()).searchParams.has('steps'));
   A.equal(b.prompts[0].id,99465);
   await p.selectOption('#decoder28','v0.2');
   const b2=await record();A.equal(b2.decoder,'v0.2');
   await p.selectOption('#basis02','clean');const alt=await record();
   A.equal(alt.training.basis,'clean');A.notEqual(alt.training.initialGraph,b.training.initialGraph);A.equal(alt.weightsSha!==b2.weightsSha,true);
   A.equal(alt.training.signature,b2.training.signature);
   for (const v of versions){
      if(await p.inputValue('#decoder28')!==v)await p.selectOption('#decoder28',v);
      const clean=await record();A.equal(clean.decoder,v);A.equal(clean.training.basis,'clean');
      await p.selectOption('#basis02','w14');const mask=await record();
      A.equal(mask.training.signature,clean.training.signature);A.equal(mask.featureSha,clean.featureSha);
      A.notEqual(mask.training.initialGraph,clean.training.initialGraph);A.deepEqual(mask.prompts,clean.prompts);
      await p.selectOption('#basis02','clean');const back=await record();
      A.equal(back.result.sha,clean.result.sha);
   }
   const cloud=p.locator('#cloud');await cloud.scrollIntoViewIfNeeded();await cloud.click();
   const cl=await record();A.ok(cl.rows[0].point.screen);
   const box=await cloud.boundingBox(),mx=box.x+.5*box.width,my=box.y+.5*box.height;
   await p.mouse.move(mx,my);await p.mouse.down();await p.mouse.move(mx+41,my+15,{steps:7});await p.mouse.up();
   await ready(1);await cloud.click({position:{x:box.width*.61,y:box.height*.57},modifiers:['Control']});
   const orbit=await record(2);
   A.notDeepEqual(orbit.rows[0].point.ray31.R,orbit.rows[1].point.ray31.R);
   const k=await go('d_kitchen',1,434,27,'v0.1');
   A.equal(k.prompts[0].id,97734);await shot('kitchen');
   for(const [before,now] of [['v0.0-wb','v0.1'],['v0.1','v0.2'],['v0.2','v0.3']]){
      const item=require('./catalog.json').scan97.rounds.matched[now];
      const historical=await go('scan97',29,298,347,before,'&weightsSha='+item.previous.w14);
      A.equal(historical.decoder,now);A.equal(historical.weightsSha,item.bindings.w14);
      A.equal(historical.training.signature,item.sha);A.deepEqual(a.prompts,historical.prompts);
   }
   const init=await go('scan97',23,599,336,'v0.3');
  const add=async(x,y,mod)=>{
   const photo=p.locator('#photo');await photo.scrollIntoViewIfNeeded();
   const position=await photo.evaluate((cv,q)=>({x:q.x*cv.clientWidth/cv.width,y:q.y*cv.clientHeight/cv.height}),{x,y});
   await photo.click({position,modifiers:[mod]})
  };
  await add(509,383,'Control');await ready(2);await add(353,164,'Alt');
  const multi=await record(3);A.deepEqual(multi.prompts.map(r=>r.label),[1,1,0]);
  for(const key of versions){
    await p.selectOption('#decoder28',key);
    const r=await record(3);A.equal(r.decoder,key);A.deepEqual(r.prompts,multi.prompts)
  }
  await p.selectOption('#basis02','clean');A.deepEqual((await record(3)).prompts,multi.prompts);
  await p.selectOption('#basis02','w14');A.equal((await record(3)).result.sha,multi.result.sha);
  await p.click('#undo28');await ready(2);await p.click('#undo28');A.equal((await record()).result.sha,init.result.sha);
  await p.click('#clear28');await ready(0);
  const home=await p.goto(base);A.equal(home.headers()['x-gsn-release'],'gsn-v02-budget-release');
  await ready(0);A.equal(await p.inputValue('#decoder28'),'v0.0');A.equal(await p.inputValue('#basis02'),'w14');
  A.equal(await p.locator('#iterations02').count(),0);
  A.deepEqual(report.errors,[]); A.ok(report.tests.length>=14);
  report.more=['signed multiselect','undo','clear','3D viewport','SH','mobile','basis change','fixed W14 schedule','switch versions','default'];
  report.pass=true
 }catch(e){
  report.failure=e.stack;report.state=await state();console.log('Error state',JSON.stringify(report.state));
  await shot('failure').catch(()=>{});throw e
 }finally{
  await browser.close();fs.writeFileSync(root+'.json',JSON.stringify(report,null,2)+'\n')
 }
}
main().catch(e=>{console.error(e.stack);process.exitCode=1});
