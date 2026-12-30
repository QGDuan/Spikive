const fs=require('node:fs'),path=require('node:path'),url=require('node:url'),os=require('node:os');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=path.join(__dirname,'..');
const work=process.argv.includes('--preview')?'/dev/shm/gsn6/eval/render-preview':root+'/web';
const dest=process.argv.includes('--preview')?'/dev/shm/gsn6/eval/shots':root+'/live/checks/render';
const base=process.env.GSN_RENDER_URL||url.pathToFileURL(work+'/render.html').href;
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 try{
  const errors=[],p=await browser.newPage({viewport:{width:1440,height:960},acceptDownloads:true});
  p.on('pageerror',e=>{errors.push(e.message);console.error(e)});
  p.on('requestfailed',r=>errors.push(r.url()));
  const ready=async()=>{
   await p.waitForFunction(()=>{const v=document.querySelector('#loading');return v.hidden||v.innerText!=='正在读取图像'});
   assert(await p.isHidden('#loading'),await p.innerText('#loading'));
   await p.waitForFunction(()=>document.querySelector('#reference').naturalWidth>0)
  };
  fs.mkdirSync(dest,{recursive:true});
  const shot=async(id,name)=>p.locator(id).screenshot({path:dest+'/'+name+'.png'});
  const checkWidth=async w=>{
    await p.setViewportSize({width:w,height:950});
    const [doc,win,text,small]=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth,document.body.innerText,
      Array.from(document.querySelectorAll('.r-caption,.r-slide,.r-sub,.intro,.nav')).filter(i=>i.scrollWidth>i.clientWidth+2).map(v=>v.outerHTML.slice(0,120))]);
    assert(doc<=win+1,JSON.stringify([doc,win]));
    assert(!/NaN|Infinity|undefined/.test(text));
    assert.equal(small.length,0,JSON.stringify([w,small]));
  };
  await p.goto(base);await ready();
  const data=await p.evaluate(()=>FHGS_RENDER);
  const scenes=Object.keys(data.appearance);
  assert.equal(await p.locator('#appearance-body tr').count(),scenes.length+2);
  if(!data.preview)assert.equal(scenes.length,8);
  for(const w of [1440,1250,1110,1024,900,831,812,768,620,580,400,390,360,320]){
    await checkWidth(w);
    if(w===1440||w===390)await shot('.stage','stage'+w);
  }
  await checkWidth(1440);
  const rgb=await p.evaluate(()=>document.querySelector('#split').toDataURL().slice(0,10000));
  await p.click('#layer [data-layer="error"]');
  const err=await p.evaluate(()=>document.querySelector('#split').toDataURL().slice(0,10000));
  assert.notEqual(err,rgb);
  const box=await p.locator('#split').boundingBox();
  await p.mouse.move(box.x+.7*box.width,box.y+.2*box.height);await p.mouse.down();await p.mouse.move(box.x+.34*box.width,box.y+.3*box.height,{steps:5});await p.mouse.up();
  assert(Math.abs(+(await p.inputValue('#slider'))-340)<=2);
  await shot('.stage','error');await p.click('#reset');assert.equal(await p.inputValue('#slider'),'500');
  await p.click('#layer [data-layer="color"]');
  for(const s of scenes){
   await p.selectOption('#scene',s);await ready();
   for(const method of data.methods.slice(1)){
    await p.selectOption('#method',method);await ready();
    const d=data.appearance[s],q=d.scores.frame[method];
    assert((await p.innerText('#psnr')).includes(q.psnr.toFixed(3)));
    assert((await p.innerText('#ssim')).includes(q.ssim.toFixed(5)));
    const camera=await p.innerText('#camera');assert(camera.includes(s)&&camera.includes(String(d.view)));
    assert.equal(await p.inputValue('#table-method'),method);
    assert.deepEqual(await p.evaluate(()=>{const c=document.querySelector('#split');return [c.width,c.height]}),d.size);
   }
  }
  await p.selectOption('#subset','train');await p.selectOption('#table-method','dc');await ready();
  await p.selectOption('#subset','held');await p.selectOption('#table-method','profile');await ready();
  const first=scenes[0];
  await p.click('#appearance-body button[data-key="'+first+'"]');await ready();
  assert.equal(await p.inputValue('#scene'),first);
  await shot('#metrics','table');
  await p.click('#constraint summary');
  assert((await p.innerText('#keep')).includes('25.0%'));
  for(const c of [-1,0,1]){
    await p.locator('#cosine').fill(String(c));
    assert((await p.innerText('#keep')).includes(c===1?'最终保留 25.0%':'最终保留 0.0%'));
  }
  await shot('#constraint','formula');
  for(const base of ['raw','calibrated']){
    await p.selectOption('#transfer-base',base);
    assert.equal(await p.locator('#transfer-body tr').count(),8);
    assert((await p.innerText('#transfer-gain')).includes((100*data.transfer[base].groups.all.gain).toFixed(5)));
    assert((await p.innerText('#transfer-stat')).includes(String(data.transfer[base].total.sets)));
  }
  await shot('#transfer','transfer');
  if(Object.keys(data.cold).length){
   assert.equal(await p.locator('#cold-body tr').count(),Object.keys(data.cold).length+2);
   for(const metric of ['psnr','ssim','coverage','n']){
    await p.selectOption('#metric',metric);
    for(const step of data.steps){await p.selectOption('#step',String(step));assert((await p.innerText('#trend-note')).includes(String(step)))}
    assert.equal(await p.locator('#trend polyline').count(),2);
   }
   await p.selectOption('#metric','psnr');await shot('#cold','cold');
   await p.locator('#cold-body button').first().click();
   await checkWidth(390);await shot('#cold','cold-mobile')
  }else if(process.argv.includes('--final'))throw Error('missing paired cold-start results');
  assert.deepEqual(errors,[]);
  console.log('OK',scenes.length,'render scenes,',data.methods.length,'appearance modes,',Object.keys(data.cold).length,'paired cold scenes; split, residuals, 14 widths');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
