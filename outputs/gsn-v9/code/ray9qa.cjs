const path=require('path'),os=require('os'),fs=require('fs');
const {chromium}=require('playwright');
const port=process.env.GSN_PORT||'8789';
const url='http://127.0.0.1:'+port,scenes=Object.keys(require('../ray/cameras9.json'));
const temp=process.env.GSN_RAY_TMP||'/dev/shm/gsn9/ray';
const V=path.resolve(__dirname,'..'),save=process.env.KEEP?V+'/checks':temp;
const full=process.argv.includes('full'),mobile=process.argv.includes('mobile');
const expect=(x,msg)=>{if(!x)throw Error(msg)};
let browser;
(async()=>{
 browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 const context=await browser.newContext({viewport:mobile?{width:390,height:844}:{width:1440,height:900},deviceScaleFactor:mobile?2:1,isMobile:mobile,hasTouch:mobile,acceptDownloads:true});
 const p=await context.newPage(),errors=[],rows=[];
 p.on('pageerror',err=>{console.error(err);errors.push(err.message)});
 p.on('console',e=>{if(e.type()==='error'||e.type()==='warning')console.error('page',e.text())});
 p.on('response',r=>{if(!r.ok())console.error(r.status(),r.url())});
 const text=async id=>(await p.locator('#'+id).innerText()).trim();
 const ready=async ()=>{
  await p.waitForFunction(()=>document.querySelector('#state').dataset.kind==='error'||(!document.querySelector('#view').disabled&&document.querySelector('#photo-load').hidden&&document.querySelector('#state').dataset.kind==='ready'),null,{timeout:45000});
  if((await p.getAttribute('#state','data-kind'))==='error')throw Error(await text('state'));
  await p.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));
 };
 async function shot(key){await p.screenshot({path:save+'/ray9-'+key+(mobile?'-mobile':'')+'.jpg',quality:90,fullPage:mobile})}
 async function sample(selector,fx=.5,fy=.5){
  const area=await p.locator(selector).boundingBox();
  const x=area.x+area.width*fx,y=area.y+area.height*fy;
  if(mobile)await p.touchscreen.tap(x,y);else await p.mouse.click(x,y);await ready()
 }
 async function inspect(){
  return await p.evaluate(()=>{
   const v=id=>document.getElementById(id),read=id=>v(id).innerText;
   return {scene:v('scene').value,teacher:v('teacher').value,method:v('method').value,count:read('count'),ms:read('ms'),seed:read('seed'),status:read('state'),legend:read('labelInfo'),semHidden:v('semToggle').hidden,classes:v('legend').children.length};
  })
 }
 async function download(sem){
  const [d]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
  const buffer=fs.readFileSync(await d.path()),pos=buffer.indexOf('end_header\n')+11,header=buffer.toString('ascii',0,pos);
  const n=Number(header.match(/element vertex (\d+)/)[1]),stride=sem?23:19;
  expect(buffer.length===pos+stride*n,'PLY length');
  const count=Number((await text('count')).replaceAll(',',''));
  let labeled=0;const ids=new Set(),k=sem?Number(await p.getAttribute('#legend [aria-pressed=true]','data-class')):null;
  for(let i=0;i<n;i++){
   ids.add(buffer.readUInt32LE(pos+i*stride+15));
   if(k)expect(buffer[pos+i*stride+19]===k,'class mismatch');if(sem&&buffer[pos+i*stride+19])labeled++
  }
  expect(ids.size===n,'ID mismatch');expect(count===(sem?labeled:n),'PLY count');await d.delete();console.log('verified',n,'PLY rows')
 }
 await p.goto(url+'/');await ready();console.log(await inspect());await shot('start');
 await sample('#cloud',.58,.58);console.log(await inspect());await shot('pick3d');
 await p.selectOption('#example','0');await ready();console.log(await inspect());await shot('can');
 await download(false);
 await p.click('#isolate');await ready();await shot('isolate');
 await p.click('#allCloud');await p.click('#semToggle');await ready();console.log(await inspect());await shot('semantic');await download(true);
 await sample('#cloud',.58,.58);console.log(await inspect());await shot('class');
 if(!(await text('seed')))await p.locator('#legend button').nth(1).click();
 await download(true);
 await p.click('#semToggle');await ready();
 if(full){
  for(const sc of scenes){
   await p.selectOption('#scene',sc);await ready();
   for(const t of ['sam1','sam2','dinov3','radio','live']){
    if((await p.inputValue('#teacher'))!==t)await p.selectOption('#teacher',t);
    await ready();
    await p.click('#allCloud');
    if(t==='sam1')await shot('full-'+sc);
    await sample('#cloud');const click=await inspect();
    await sample('#photo');const photo=await inspect();
    await p.selectOption('#example',{index:1});await ready();
    const a=await inspect(),nCam=await p.locator('#view option').count();
    if(nCam>1){await p.selectOption('#view',{index:1});await ready();expect((await inspect()).count===a.count,'cross-view ID count')}
    expect(a.semHidden===(t==='live'),'invalid semantic head '+sc+' '+t);
    if(t!=='live'){
     await p.click('#semToggle');await ready();
     await p.locator('#legend button').nth(1).click();await ready()
    }
    const b=await inspect();
    expect(a.method===(t==='live'?'observed':'confirm'),'wrong method '+a.method);
    expect(click.seed.includes('三维')&&photo.seed.includes('相机'),'miss '+sc+'/'+t);
    const row={sc,t,method:a.method,click:click.seed,photo:photo.seed,example_seed:a.seed,example:a.count,ms:a.ms,classes:b.classes,selected:b.legend,selected_n:b.count};
    console.log(JSON.stringify(row));rows.push(row);
    if(t!=='live')await p.click('#semToggle');
    await ready();
   }
  }
  fs.writeFileSync(V+'/metrics/ray9browser.json',JSON.stringify({rows,errors},null,2))
 }
 expect(!errors.length,'page exception');
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>browser?.close());
