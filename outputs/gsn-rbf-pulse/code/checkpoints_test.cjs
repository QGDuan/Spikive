// End-to-end offline test. Optional CHECKPOINT_SHOTS saves representative PNGs.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),{execFileSync}=require('node:child_process');
let driver;
try{driver=require('playwright')}catch{
 driver=require('playwright')
}
const python=process.env.PYTHON||'python3';
const refs=JSON.parse(execFileSync(python,['pack_checkpoints.py','--reference'],{
 cwd:__dirname,env:{...process.env,PYTHONDONTWRITEBYTECODE:'1',OPENBLAS_NUM_THREADS:'1'},maxBuffer:8<<20
}));
const root=path.resolve(__dirname,'..','checkpoints'),shots=process.env.CHECKPOINT_SHOTS;
(async()=>{
 const browser=await driver.chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--disable-gpu']});
 const page=await browser.newPage({viewport:{width:1480,height:960}});
 page.setDefaultTimeout(18000);
 const errors=[];
 page.on('pageerror',e=>{console.error(e);errors.push(e.message)});
 page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('remote '+r.url())});
 if(shots)fs.mkdirSync(shots,{recursive:true});
 const shot=async key=>{if(shots)await page.screenshot({path:path.join(shots,key+'.png')})};
 const ready=()=>page.waitForFunction(()=>!busy&&$('wait').hidden&&cards.every(a=>a.model.key===a.select.value&&a.img.complete&&a.img.naturalWidth===cam.w));
 const state=()=>page.evaluate(()=>cards.map(a=>[a.model.key,a.result.seed,a.result.ids.length,a.result.ends.length]));
 try{
  await page.goto(pathToFileURL(path.join(root,'index.html')).href);
  await ready();
  assert.deepEqual(await page.evaluate(()=>[point.x,point.y,point.cam]),[635,574,12]);
  const first=await state();
  assert.equal(first[0][0],'room-base-1500');assert.equal(first[1][0],'room-mass-1500');
  assert.notEqual(first[0][1],first[1][1]);
  await shot('room');
  await page.click('#cams button:last-child');await ready();
  assert.deepEqual(await state(),first);
  await page.click('[data-view=diff]');await shot('room-other');
  const box=await page.locator('.frame').nth(1).boundingBox();
  await page.mouse.click(box.x+box.width*.52,box.y+box.height*.48);
  assert(await page.evaluate(()=>point.cam===cam.id&&cam.id===16&&cards.every(a=>a.result.seed===a.model.picks[cam.id][point.y*cam.w+point.x])));
  await page.click('#larger');await page.click('#zoom');
  await page.click('[data-view=mask]');
  await page.getByRole('button',{name:'深色地毯'}).click();await ready();
  assert.deepEqual(await state(),first);
  await page.click('#prev');assert(await page.evaluate(()=>beat===stop-1));
  await page.click('#next');assert(await page.evaluate(()=>beat===stop));
  await page.click('#swap');await ready();assert.deepEqual(await state(),first.slice().reverse());
  await page.click('#swap');await ready();
  await page.locator('.method').first().selectOption('fast');
  assert(await page.evaluate(()=>cards[0].result.stage===1));
  await page.locator('.method').first().selectOption('relay');
  let models=0,cases=0,missing=0;
  for(const sc of await page.evaluate(()=>Object.keys(checkpoints.scenes))){
   await page.selectOption('#scene',sc);await ready();
   assert.equal(await page.evaluate(()=>sceneKey),sc);
   if(sc!=='room')await shot(sc);
   const keys=await page.evaluate(()=>Array.from(cards[0].select.options,o=>o.value));
   for(const key of keys){
    await page.locator('.checkpoint').first().selectOption(key);await ready();
    const result=await page.evaluate(batch=>{
     const model=cards[0].model;
     const bad=[];
     const fnv=ids=>{let d=2166136261;for(let x of ids)d=Math.imul(d^x,16777619)>>>0;return d};
     model.clock=0xffffffff-1;
     let missing=0;
     for(const row of batch){
       const view=scene.views.find(v=>v.id===row.cam),s=model.picks[row.cam][row.y*view.w+row.x];
       if(row.seed!==s)bad.push(['seed',s,row.seed]);
       if(s<0)missing++;
       for(const mode of ['fast','relay']){
         const r=decode(model,s,mode),[hash,n,waves,reads]=row[mode];
         if(hash!==fnv(r.ids)||r.ids.length!==n||reads!==r.reads||waves.length!==r.ends.length||waves.some((x,i)=>x!==r.ends[i]))
           bad.push([mode,row.cam,s,n,r.ids.length,reads,r.reads])
       }
     }
     return {key:model.key,count:batch.length,missing,bad}
    },refs[key]);
    console.log(JSON.stringify(result));
    assert.equal(result.key,key);assert.deepEqual(result.bad,[]);
    models++;cases+=result.count;missing+=result.missing
   }
  }
  await page.setViewportSize({width:390,height:840});
  await page.selectOption('#scene','room');await ready();
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await shot('mobile');
  assert.deepEqual(errors,[]);assert.equal(models,Object.keys(refs).length);
  console.log(JSON.stringify({models,cases,missing,decodeChecks:cases*2,errors,browser:await browser.version()}))
 }catch(e){await shot('error');throw e}
 finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
