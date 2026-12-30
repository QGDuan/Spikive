const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=path.join(__dirname,'..'),dir=root+'/live/checks/play';
const base=process.env.GSN_PLAY_URL||'http://127.0.0.1:8786/play.html';
fs.mkdirSync(dir,{recursive:true});
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 try{
  const errors=[],p=await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true,deviceScaleFactor:2});
  p.on('pageerror',e=>errors.push(e.message));
  const session=await p.context().newCDPSession(p);
  const ready=async()=>{
   await p.waitForFunction(()=>document.querySelector('#state')?.dataset.kind==='error'||
    (!document.querySelector('#method').disabled&&document.querySelector('#photo-load').hidden));
   assert.equal(await p.getAttribute('#state','data-kind'),'ready',await p.innerText('#state'));
  };
  const touch=async(type,points)=>session.send('Input.dispatchTouchEvent',{type,touchPoints:points.map(([x,y],id)=>({x,y,id}))});
  await p.goto(base);await ready();
  const initial=await p.innerText('#seed');
  await p.tap('#plus-photo');assert.equal(await p.innerText('#home-photo'),'2×');
  const box=await p.locator('#photo').boundingBox();
  const x=box.x+box.width/2,y=box.y+box.height/2;
  await touch('touchStart',[[x,y]]);
  await touch('touchMove',[[x+20,y+20]]);
  await touch('touchMove',[[x+44,y+34]]);
  await touch('touchEnd',[]);await ready();
  assert.equal(await p.innerText('#seed'),initial);
  await p.touchscreen.tap(x,y);await ready();
  assert.equal(await p.inputValue('#example'),'custom');
  assert.notEqual(await p.innerText('#seed'),initial);
  assert(!(await p.isDisabled('#save')));
  await p.locator('#cloud').scrollIntoViewIfNeeded();
  const c=await p.locator('#cloud').boundingBox(),u=c.x+c.width/2,v=c.y+c.height/2;
  await touch('touchStart',[[u-25,v],[u+25,v]]);
  await touch('touchMove',[[u-40,v],[u+40,v]]);
  await touch('touchMove',[[u-50,v],[u+50,v]]);
  await touch('touchEnd',[]);
  await p.waitForFunction(()=>parseFloat(document.querySelector('#home').innerText)>1.5);
  await p.waitForTimeout(300);await p.tap('#reset');await p.waitForFunction(()=>document.querySelector('#home').innerText==='1×',null,{timeout:3000});
  await p.tap('#play');
  await p.waitForFunction(()=>document.querySelector('#wave').value==='1');
  await p.tap('#last');await ready();
  await p.screenshot({path:dir+'/touch.png',fullPage:true});
  assert.deepEqual(errors,[]);
  console.log('OK 390x844 DPR 2, touch zoom, pan, free tap, 2-finger pinch, reset and waves');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
