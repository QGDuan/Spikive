'use strict';
const path=require('node:path'),fs=require('node:fs'),http=require('node:http'),os=require('node:os'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const port=18834,d=process.env.R+'/'+(process.argv[2]||'wave');
const mime={'.html':'text/html','.css':'text/css','.bin':'application/octet-stream','.js':'text/javascript','.json':'application/json'};
function verify(){
 const layers=[...document.querySelectorAll('[data-wave-layer]')],stats={count:count(),teacher:teacher(),name:$('className').innerText,n:result?.ids.length,seed:result?.seed,wave:Number($('wave').value),max:lastWave(),layers:[]};
 for(const layer of layers){
  const src=layer.dataset.waveLayer,t=Number(layer.dataset.beat),map=src==='cloud'?idbuf:picks[view()];
  const a=layer.getContext('2d').getImageData(0,0,layer.width,layer.height).data;
  const from=result.waves[t-1]||0,to=result.waves[t];
  let expected=0,actual=0,different=0,total=0;
  for(let k=0;k<map.length;k++){
   const id=map[k],rank=id<0?0:order[id],front=rank>from&&rank<=to;
   const painted=a[k*4]===255&&a[k*4+1]===188&&a[k*4+2]===78;
   if(front)expected++;
   if(painted)actual++;
   if(painted!==front)different++;
   if(rank>0)total++
  }
  stats.layers.push({src,t,from,to,expected,actual,different,total})
 }
 return stats
}
const server=http.createServer((req,res)=>{
 try{
 const url=new URL(req.url,'http://127.0.0.1').pathname.slice(1)||'index.html';
 assert(!url.includes('..')&&!url.startsWith('/'));const file=path.join(d,url);
 const raw=fs.readFileSync(file),data=url==='play12.js'?Buffer.from(raw.toString('utf8').replace('const $=id=>document.getElementById(id);','const $=id=>document.getElementById(id);\nwindow.verify14='+verify.toString()+';')):raw;
 res.writeHead(200,{'Content-Type':mime[path.extname(url)],'Content-Length':data.length});res.end(data)
 }catch(e){res.writeHead(404);res.end()}
});
(async()=>{
 await new Promise(resolve=>server.listen(port,'127.0.0.1',resolve));
 let b;
 try{
 b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 const p=await b.newPage({viewport:{width:1280,height:800}});
 const errors=[],results={};
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 await p.goto('http://127.0.0.1:'+port+'/');
 const ready=who=>p.waitForFunction(w=>{const $=k=>document.getElementById(k);return $('teacher').value===w&&$('state').dataset.kind==='ready'&&$('cloud').dataset.render==='full'&&!$('snapshot').disabled},who);
 const get=async()=>p.evaluate(()=>window.verify14());
 const alpha=fs.readFileSync(path.join(d,'play12.js'),'utf8').includes('function visibleMask14(');
 const wait=()=>p.waitForFunction(()=>document.querySelector('[data-wave-layer=cloud]')?.dataset.beat>=3);
 await ready('sam2');
 const box=await p.locator('#cloud').boundingBox();
 await p.mouse.click(box.x+box.width*.48,box.y+box.height*.5);
 await wait();results.auto=await get();
 assert(results.auto.count===results.auto.n&&results.auto.layers.length===2);
 await p.screenshot({path:'metrics/pulse_auto.png'});
 await p.waitForFunction(()=>document.querySelector('[data-wave-layer=cloud]')?.dataset.beat>=8);
 results.mid=await get();await p.screenshot({path:'metrics/pulse_mid.png'});
 await p.waitForFunction(()=>!document.querySelector('[data-wave-layer]'));
 if(alpha)await p.waitForFunction(()=>document.getElementById('cloud').dataset.coverage14==='alpha');
 results.final=await get();assert(results.final.count===results.auto.count&&results.final.wave===results.final.max);
 await p.screenshot({path:'metrics/pulse_final.png'});
 await p.click('#play');await wait();results.manual=await get();
 assert(results.manual.wave<results.manual.max&&results.manual.count<results.manual.n);
 await p.screenshot({path:'metrics/pulse_manual.png'});
 await p.click('#last');
 if(alpha){
  await p.selectOption('#example','0');await wait();
  const shot=p.waitForEvent('download');await p.click('#snapshot');
  const saved=await shot;
  const raw=fs.readFileSync(await saved.path());
  assert.equal(raw.toString('ascii',1,4),'PNG');
  assert.equal(await p.evaluate(()=>document.getElementById('cloud').dataset.coverage14),'alpha')
 }
 await p.selectOption('#example','0');await wait();
 const download=p.waitForEvent('download');await p.click('#save');
 const file=await download.then(d=>d.path()),n=Number(fs.readFileSync(file).subarray(0,1024).toString('ascii').match(/element vertex (\d+)/)[1]);
 results.export=await get();
 assert(results.export.n===n&&results.export.layers.length===0);
 await p.selectOption('#example','0');await wait();
 // Manual controls can take over and pause while the automatic wave is running.
 await p.click('#play');await wait();
 await p.click('#play');await wait();results.paused=await get();
 assert(results.paused.wave<results.paused.max&&results.paused.count<results.paused.n);
 await p.waitForTimeout(360);
 assert.deepEqual(await get(),results.paused);
 await p.click('#last');await p.selectOption('#example','0');await wait();
 const rapid=await p.evaluate(async()=>{
  const box=document.getElementById('teacher');
  const begin=performance.now();let stale=false;
  for(const t of ['sam1','radio','dinov3','sam1','radio','dinov3']){
    box.value=t;box.dispatchEvent(new Event('change'));
    if(document.querySelector('[data-wave-layer]'))stale=true;
    await new Promise(ok=>setTimeout(ok,10))
  }
  while(document.getElementById('save').disabled||document.getElementById('cloud').dataset.render!=='full'){
    if(performance.now()-begin>5000)throw Error('timeout');
    await new Promise(requestAnimationFrame)
  }
  return {stale,ms:performance.now()-begin}
 });
 results.rapid=rapid;assert(!rapid.stale);
 await wait();results.return=await get();assert.equal(results.return.teacher,'dinov3');
 await p.mouse.move(box.x+200,box.y+300);await p.mouse.down();await p.mouse.move(box.x+250,box.y+350,{steps:3});await p.mouse.up();
 results.orbit=await get();assert.equal(results.orbit.layers.length,0);
 await p.emulateMedia({reducedMotion:'reduce'});await p.selectOption('#teacher','sam2');await ready('sam2');
 results.reduced=await get();assert.equal(results.reduced.layers.length,0);
 assert.deepEqual(errors,[]);
 fs.writeFileSync('metrics/pulse.json',JSON.stringify(results,null,1));
 for(const k of ['manual','auto','mid','return','paused']){
   for(const layer of results[k].layers){assert.equal(layer.different,0);assert(layer.expected>0)}
 }
 console.log('PASS',results)
 }finally{await b?.close();server.closeAllConnections();server.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
