const fs=require('node:fs'),path=require('node:path'),url=require('node:url'),os=require('node:os');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=path.join(__dirname,'..'),mock=process.argv.includes('--mock');
const base='http://127.0.0.1:'+(mock?8766:8756)+'/';
const dir=mock?'/dev/shm/gsn6/eval/mock':root+'/live/checks/real';
fs.mkdirSync(dir,{recursive:true});
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 try{
  const errors=[],p=await browser.newPage({viewport:{width:1440,height:960},acceptDownloads:true});
  p.on('pageerror',e=>{errors.push(e.message);console.error(e)});
  p.on('requestfailed',r=>errors.push(r.url()));
  const ready=async(n=1)=>{
   await p.waitForFunction(cnt=>typeof busy==='function'&&!pending&&rgb&&rgb.complete&&(rows.length===cnt||document.querySelector('#state').innerText.includes('失败')),n,{timeout:80000});
   const txt=await p.innerText('#state');
   assert(!txt.includes('失败'),txt+': '+await p.innerText('#time'));
   await p.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));
  };
  const shot=name=>p.screenshot({path:dir+'/'+name+'.png',fullPage:true});
  const sample=()=>p.evaluate(()=>rows.map(r=>[r.seed,r.n,r.sha256]));
  const download=async()=>{
   const [dl]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
   const buf=fs.readFileSync(await dl.path()),marker=Buffer.from('end_header\n'),n=await p.evaluate(()=>rows[active].n);
   const split=buf.indexOf(marker)+marker.length,head=buf.subarray(0,split).toString();
   assert(head.includes('element vertex '+n+'\n'));assert(head.includes('float semantic_31'));
   assert.equal(buf.length-split,n*440);return buf.length;
  };
  const method=async(m,n=1)=>{
    await p.click('#methods button[data-name="'+m+'"]');await ready(n);
    assert.equal(await p.evaluate(()=>method),m);
  };
  const prompt=async(x,y,n=1)=>{
   const r=await p.locator('#photo').boundingBox(),w=await p.evaluate(()=>[pic.width,pic.height]);
   await p.mouse.click(r.x+(x+.5)*r.width/w[0],r.y+(y+.5)*r.height/w[1]);await ready(n)
  };
  await p.goto(base);await ready();
  assert.equal(await p.inputValue('#scene'),'scan97');assert.equal(await p.evaluate(()=>method),'observed');
  assert.equal(await p.locator('#scene option').count(),8);
  assert.equal(await p.locator('#methods button').count(),6);
  const initial=await sample();
  assert((await p.innerText('#time')).includes('CPU '));
  if(!mock&&process.argv.includes('--updated'))assert((await p.innerText('#appearance')).includes('校准外观'));
  await shot('scan97');
  const [png]=await Promise.all([p.waitForEvent('download'),p.click('#snapshot')]);
  const image=fs.readFileSync(await png.path());assert.equal(image.readUInt32BE(16),1830);assert.equal(image.readUInt32BE(20),940);
  fs.writeFileSync(dir+'/snapshot.png',image);
  console.log('scan97',initial,await download());
  for(const w of [320,360,390,568,768,845,1024,1290]){
   await p.setViewportSize({width:w,height:930});
   const check=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
   assert(check[0]<=check[1]+1,JSON.stringify(check));
   if(w===390)await shot('mobile')
  }
  await p.setViewportSize({width:1440,height:960});
  await p.selectOption('#view','43');await ready();assert.deepEqual(await sample(),initial);
  await shot('cross');
  await p.selectOption('#view','23');await ready();
  const methods=['v5','base','surface','boundary','joint','observed'];
  for(const m of methods) {
   await method(m);
   const d=await sample();
   if(m==='v5')assert.equal(d[0][1],8583);
   if(mock)assert.equal(d[0][1],Math.ceil(8583/(methods.indexOf(m)+1)));
   console.log(m,d[0].slice(0,2))
  }
  assert.deepEqual(await sample(),initial);
  const box=await p.locator('#cloud').boundingBox();
  const orig=await p.evaluate(()=>cloud.toDataURL());
  await p.mouse.move(box.x+80,box.y+180);await p.mouse.down();await p.mouse.move(box.x+180,box.y+150,{steps:8});await p.mouse.up();
  await p.waitForFunction(before=>cloud.toDataURL()!==before,orig);
  await p.click('#clear');await ready(0);
  await prompt(498,376);assert.deepEqual(await sample(),initial);
  await p.check('#batch');await prompt(470,390,2);await method('v5',2);
  await p.click('#history button:first-child');
  assert.equal(await p.evaluate(()=>active),0);
  await method('observed',2);assert.equal(await p.evaluate(()=>active),0);
  assert.deepEqual((await sample())[0],initial[0]);
  await p.uncheck('#batch');
  await p.goto(base+'?scene=truck&idx=7&method=observed');await ready();
  assert.equal(await p.inputValue('#example'),'7');await shot('truck');
  const reference=sc=>{
   const table=fs.readFileSync(root+'/eval/verify/'+sc+'.csv','utf8').trim().replace(/^\uFEFF/,'').split(/\r?\n/);
   const col=table.shift().split(',');
   return table.map(r=>Object.fromEntries(r.split(',').map((v,i)=>[col[i],v]))).filter(r=>r.direction==='A'&&r.click==='0'&&r.source==='True');
  };
  const scenes=await p.evaluate(()=>Object.keys(catalog));let views=0;
  for(const sc of scenes) {
   if(sc!==await p.inputValue('#scene')){
    await p.selectOption('#scene',sc);await ready();
   }
   const c=reference(sc).find(r=>r.idx===(sc==='truck'?'7':'0'));assert(c);
   if(c.idx!==await p.inputValue('#example')){await p.selectOption('#example',c.idx);await ready()}
   const got=await sample();
   console.log(sc,c.name,got[0][1]);
   if(!mock&&fs.existsSync(root+'/eval/'+sc+'.csv')){
     const lines=fs.readFileSync(root+'/eval/'+sc+'.csv','utf8').trim().replace(/^\uFEFF/,'').split(/\r?\n/);
     const cols=lines.shift().split(',');
     const ref=lines.map(r=>Object.fromEntries(r.split(',').map((v,i)=>[cols[i],v])))
        .find(r=>r.direction==='A'&&r.click==='0'&&r.source==='True'&&r.idx===c.idx&&r.method==='observed');
     if(ref){assert.equal(got[0][1],+ref.n);assert.equal(got[0][0],+ref.seed)}
   }
   if(['bonsai','scan24','room'].includes(sc))await shot(sc);
   const vs=await p.evaluate(()=>catalog[scene()].map(t=>t.view));
   for(const view of vs){await p.selectOption('#view',String(view));await ready();assert.deepEqual(await sample(),got);views++}
   await method('v5');const v5=await sample();assert.equal(v5[0][0],+c.seed);assert.equal(v5[0][1],+c.n);
   await method('observed');assert.deepEqual(await sample(),got)
  }
  assert.equal(views,18);
  assert.deepEqual(errors,[]);
  console.log('OK 8 scenes 18 camera views, 6 methods, arbitrary rays, multi-click, PLY, rotation, mobile')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
