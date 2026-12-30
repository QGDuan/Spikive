// Local QA: snapshots and frame timings from the shipped browser code, without a GPU.
const path=require('path'),os=require('os'),fs=require('fs');
const {chromium}=require('playwright');
const url='http://127.0.0.1:'+(process.env.GSN_PORT||'8789')+'/';
const cams=require('../ray/cameras9.json');
const V=path.resolve(__dirname,'..');
const expect=(ok,why)=>{if(!ok)throw Error(why)};
let browser;
(async()=>{
 browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const p=await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:1,acceptDownloads:true});
 const err=[];p.on('pageerror',e=>{console.error(e.message);err.push(e.message)});
 const ready=async()=>{
  await p.waitForFunction(()=>document.querySelector('#state').dataset.kind==='ready'&&!document.querySelector('#view').disabled&&(document.body.classList.contains('local')||document.querySelector('#photo-load').hidden),null,{timeout:40000});
  await p.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))))
 };
 const test=[],stats=[];
 await p.goto(url);await ready();
 for(const sc of (process.argv.length>2?process.argv.slice(2):Object.keys(cams))){
  if((await p.inputValue('#scene'))!==sc)await p.selectOption('#scene',sc);
  await ready();
  // Read actual camera JPEG and rendered canvas in a common native-size viewport.
  for(const c of cams[sc]){
   const [w,h]=c.size;
   await p.evaluate(([w,h])=>{const el=document.querySelector('#cloud');el.style.width=w+'px';el.style.height=h+'px'},c.size);
   await p.selectOption('#view',String(c.view));await ready();
   const q=await p.evaluate(()=>{
    const cloud=document.querySelector('#cloud'),photo=document.querySelector('#photo'),w=cloud.width,h=cloud.height;
    if(w!==photo.width||h!==photo.height)throw Error('camera mismatch');
    const a=cloud.getContext('2d').getImageData(0,0,w,h).data,b=photo.getContext('2d').getImageData(0,0,w,h).data;
    let sum=0,cov=0;
    for(let k=0;k<a.length;k+=4){
     const alpha=a[k+3]/255;cov+=alpha>.5?1:0;
     for(let j=0;j<3;j++)sum+=(a[k+j]*alpha-b[k+j])**2
    }
    return {coverage:cov/(w*h),psnr:10*Math.log10(255**2/(sum/(3*w*h)))}
   });
   stats.push({sc,view:c.view,w,h,...q})
  }
  await p.evaluate(()=>{const el=document.querySelector('#cloud');el.style.width='';el.style.height=''});
  await p.selectOption('#view',String(cams[sc][0].view));await ready();
  const bounds=await p.locator('#cloud').boundingBox(),x=bounds.x+bounds.width*.55,y=bounds.y+bounds.height*.53;
  const old=await p.evaluate(()=>document.querySelector('#cloud').toDataURL('image/jpeg').slice(1000,5000));
  await p.mouse.move(x,y);await p.mouse.down();
  const samples=[];let t=performance.now();
  for(let i=1;i<=12;i++){
   await p.mouse.move(x+11*i,y-3*i);samples.push(performance.now()-t);t=performance.now();
  }
  await p.mouse.up();await p.waitForTimeout(350);await ready();
  const updated=await p.evaluate(()=>document.querySelector('#cloud').toDataURL('image/jpeg').slice(1000,5000));
  expect(updated!==old,'rotation had no effect');
  await p.mouse.wheel(0,-100);await p.waitForTimeout(320);await ready();
  const mag=await p.innerText('#home');expect(mag!=='1×','zoom failed');
  await p.mouse.click(x,y);await ready();const seed=await p.innerText('#seed'),n=await p.innerText('#count');
  expect(seed.includes('三维'),'no 3D hit after rotation '+sc);
  const row={sc,seed,n,mag,gesture_median_ms:samples.slice(1).sort((a,b)=>a-b)[5],gesture_samples_ms:samples};
  test.push(row);console.log(JSON.stringify(row));
  if(!(await p.isDisabled('#wave'))){
   await p.locator('#wave').evaluate(el=>{el.value='0';el.dispatchEvent(new Event('input'))});
   expect(await p.innerText('#count')==='1','initial wave');
   await p.click('#last');expect(await p.innerText('#count')===n,'final wave');
   await p.click('#play');await p.waitForTimeout(120);await p.click('#last')
  }
  await p.click('#semToggle');await ready();await p.mouse.move(x,y);
  await p.waitForSelector('#tooltip',{state:'visible',timeout:4000});
  const mark=await p.innerText('#tooltip');expect(mark.length>0,'tooltip');
  if(sc==='scan97'){
   const [d]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
   const buf=fs.readFileSync(await d.path());
   await p.setInputFiles('#localFile',{name:'roundtrip.ply',mimeType:'application/octet-stream',buffer:buf});
   await p.waitForFunction(()=>document.querySelector('#scene').value==='local');await ready();
   await p.click('#semToggle');await ready();
   const [d2]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
   const copy=fs.readFileSync(await d2.path());let idChanges=0,colorChanges=0,classChanges=0;
   const a=buf.subarray(buf.indexOf('end_header\n')+11),b=copy.subarray(copy.indexOf('end_header\n')+11);
   expect(a.length===b.length,'roundtrip PLY length');
   for(let j=0;j<a.length;j+=23){
    if(a.readUInt32LE(j+15)!==b.readUInt32LE(j+15))idChanges++;
    if(a[j+19]!==b[j+19])classChanges++;
    if(!a.subarray(j+20,j+23).equals(b.subarray(j+20,j+23)))colorChanges++;
   }
   row.local={idChanges,classChanges,colorChanges};console.log(row.local);
   await d.delete();await d2.delete()
  }
 }
 expect(err.length===0,'errors');
 fs.writeFileSync(V+'/metrics/ray9orbit.json',JSON.stringify({test,stats,errors:err},null,2))
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>browser?.close())
