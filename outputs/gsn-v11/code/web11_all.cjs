const path=require('node:path'),os=require('node:os'),fs=require('node:fs');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../checks'),url=process.env.URL11||'http://127.0.0.1:8792/';
// Browser integration test: actual DOM click, registered camera, PLY and SH paths.
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const root=path.resolve(__dirname,'..'),errors=[],records=[],cases=JSON.parse(fs.readFileSync(root+'/ray/examples6.json'));
 try{
  const p=await browser.newPage({viewport:{width:1192,height:795},acceptDownloads:true});
  p.setDefaultTimeout(90000);
  p.on('pageerror',e=>{errors.push(e.message);console.error(e.stack)});
  p.on('request',r=>{if(!['GET','HEAD'].includes(r.method())||r.url().includes('/labels/'))errors.push(r.url())});
  p.on('response',r=>{if(r.status()>=400)errors.push([r.url(),r.status()])});
  const wait=async (pick=false)=>{
   await p.waitForFunction(pick=>{
    const $=id=>document.getElementById(id),kind=$('state')?.dataset.kind;
    if(kind==='error')return true;
    return kind==='ready'&&!$('teacher').disabled&&!$('snapshot').disabled&&(!pick||!$('save').disabled&&(/预测|不可用|未确定/.test($('className').innerText)))
   },pick);
   if(await p.getAttribute('#state','data-kind')==='error')throw Error(await p.innerText('#state'))
  };
  const change=(id,t)=>p.evaluate(([id,t])=>{const el=document.getElementById(id);el.value=String(t);el.dispatchEvent(new Event('change'))},[id,t]);
  const sample=async (s,t,idx)=>{
   const value=await p.evaluate(()=>{
    const $=id=>document.getElementById(id),f=id=>$(id).textContent,sem=true;
    const key='gsn.3d.clicks.11g',ix=Number(localStorage.getItem(key+'.total'))||0;
    const hist=sem?JSON.parse(localStorage.getItem(key+'.'+((ix-1)%100))||'null'):null;
    const speed=v=>parseFloat(v.replace('<',''));
    return {scene:$('scene').value,teacher:$('teacher').value,seed:f('seed'),name:f('modelName'),screen:!$('semBox').hidden,
      engine:'sh11',count:Number(f('count').replaceAll(',','')),pulse:speed(f('pulseMs')),ms:speed(f('ms')),rate:f('rate'),sh:f('shInfo'),angle:!$('shell').hidden,
      predicted:sem?f('className'):'',category:hist?.category,top:hist?.cosine,recordSize:hist?.feature?.length,input:hist?.sourceFeature?.length,bound:hist?.headSha===BOOT.packs[$('scene').value+'-'+$('teacher').value].mlpSha,mode:hist?.gate,threshold:hist?.gateThreshold,
      semMs:hist?.semanticMs,stamp:hist?.plySha,pid:BOOT.packs[$('scene').value+'-'+$('teacher').value].plySha,support:hist?.observed,margin:hist?.margin}
   });
   assert.equal(value.scene,s);assert.equal(value.teacher,t);
   assert.equal(value.name,s+'/'+t+'.ply');assert.equal(true,value.screen);
   assert(value.count>0&&value.angle&&value.ms>=0&&value.pulse>=0);
   {
    assert(!value.predicted.includes('不可用'));
    if(value.predicted.includes('预测')){
     assert.equal(value.recordSize,1536);assert.equal(value.input,32);assert(value.bound);assert.equal(value.pid,value.stamp);assert(value.semMs>=0)
    }
   }
   records.push({...value,idx});return value
  };
  await p.goto(url);await wait();assert.equal(await p.inputValue('#scene'),'scan97');assert.equal(await p.inputValue('#teacher'),'sam2');
  const scenes=process.env.ONLY11?process.env.ONLY11.split(','):Object.keys(cases);
  for(const s of scenes){
   if(await p.inputValue('#scene')!==s){await change('scene',s);await wait()}
   const current=await p.inputValue('#teacher');
   for(const t of [current,...['sam1','sam2','dinov3','radio'].filter(x=>x!==current)]){
    if(t!==current){
     await p.click('#allCloud');await change('teacher',t);await wait()
    }
    const q=cases[s][0];
    // The equivalent normalized canvas click verifies real free point picking.
    await change('view',q.src);await wait();
    const bounds=await p.locator('#cloud').boundingBox();
    const [cw,ch]=await p.evaluate(()=>['width','height'].map(k=>document.getElementById('photo')[k]));
    let scale=Math.min(bounds.width/cw,bounds.height/ch);
    const x=bounds.x+bounds.width/2+(q.x+.5-cw/2)*scale,y=bounds.y+bounds.height/2+(q.y+.5-ch/2)*scale;
    await p.mouse.click(x,y);
    if(await p.isDisabled('#save')&&await p.getAttribute('#state','data-kind')!=='wait'){
     // Controls in the viewport may cover a corner. Make a second genuine click at centre.
     await p.mouse.click(bounds.x+bounds.width/2,bounds.y+bounds.height/2)
    }
    await wait(true);const primary=await sample(s,t,'free');
    console.log(s,t,primary.count,primary.ms,primary.predicted);
    if(process.env.IMAGES11&&s==='scan97')await p.screenshot({path:out+'/online-'+s+'-'+t+'.jpg',quality:88});
    for(const e of cases[s]){
     await change('example',e.idx);await wait(true);await sample(s,t,e.idx)
    }
    if(s==='scan97'){
     const key=await p.innerText('#seed'),n=await p.innerText('#count');
     const v=await p.locator('#view option').nth(1).getAttribute('value');
     await change('view',v);await wait(true);
     assert.equal(await p.innerText('#seed'),key);assert.equal(await p.innerText('#count'),n)
    }
    fs.writeFileSync(root+'/metrics/web11_clicks.json',JSON.stringify({records,errors},null,1));
   }
  }
  assert.equal(records.length,4*scenes.reduce((s,n)=>s+cases[n].length+1,0));
  assert.deepEqual(errors,[]);
  console.log('PASS',records.length)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
