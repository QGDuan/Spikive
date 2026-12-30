'use strict';
const path=require('node:path'),fs=require('node:fs'),http=require('node:http'),os=require('node:os'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const port=18835,base=path.join(__dirname,'../../gsn-v13/ray');
const mime={'.html':'text/html','.css':'text/css','.bin':'application/octet-stream','.js':'text/javascript','.json':'application/json'};
const digest=`async v=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',v)),x=>x.toString(16).padStart(2,'0')).join('')`;
function augment(s){
 return s.replace('function click3d(e){',`function click3d(e){
  window.last14={before:cloud.dataset.render,moving:orbiting,auto:!!document.querySelector('[data-wave-layer]')};
 `).replace('function pick12({u,v}){',`function pick12({u,v}){
  const measure=window.last14,hash=${digest};
  const iw=cloud.width,ih=cloud.height,ix=Math.floor(iw*u),iy=Math.floor(ih*v);
  Object.assign(measure,{frame:cloud.dataset.render,u,v,dim:[iw,ih],xy:[ix,iy],camera:[yaw,pitch,zoom,panX,panY],exact:idbuf[iy*iw+ix]});
  hash(idbuf).then(x=>measure.hit=x);
  hash(raster).then(x=>measure.rgba=x);
 `).replace(' if(seed<0){status(\'未命中高斯',` measure.nearest=seed;measure.dist=dist;
 if(seed<0)measure.done='miss';
 if(seed<0){status('未命中高斯`).replace('busy=false;\n $(\'seed\').textContent=',`busy=false;
 if(window.last14){
   const m=window.last14; m.seed=data.seed; m.n=data.ids.length;
   (${digest})(data.ids).then(d=>{m.ids=d;m.done='success'})
 }
 $('seed').textContent=`);
}
let root;
const server=http.createServer((req,res)=>{
 try{
 const url=new URL(req.url,'http://127.0.0.1').pathname.slice(1)||'index.html';
 assert(!url.includes('..')&&!url.startsWith('/'));const file=path.join(root,url);
 const data=url==='play12.js'?Buffer.from(augment(fs.readFileSync(file,'utf8'))):null;
 res.writeHead(200,{'Content-Type':mime[path.extname(url)],'Content-Length':data?.length??fs.statSync(file).size});
 if(data)res.end(data);else fs.createReadStream(file).pipe(res)
 }catch(e){res.writeHead(404);res.end()}
});
async function run(browser,mode,scene,teacher,output){
 root=mode==='base'?base:process.env.R+'/'+mode;
 const page=await browser.newPage({viewport:{width:1280,height:800},deviceScaleFactor:scene==='room'||scene==='horse'?1.6:1});
 const errors=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 await page.goto('http://127.0.0.1:'+port+'/?scene='+scene+'&teacher='+teacher);
 await page.waitForFunction(()=>document.querySelector('#state').dataset.kind==='ready'&&document.querySelector('#cloud').dataset.render==='full'&&!document.querySelector('#snapshot').disabled);
 const box=await page.locator('#cloud').boundingBox(),pt=(x,y)=>[Math.round(box.x+box.width*x),Math.round(box.y+box.height*y)];
 async function click(scenario,x,y){
  await page.evaluate(()=>{window.last14=null});
  await page.mouse.click(...pt(x,y));
  await page.waitForFunction(()=>window.last14?.done&&last14.hit&&last14.rgba,null,{timeout:5000});
  const data=await page.evaluate(()=>last14);
  assert.equal(data.frame,'full');
  if(data.done==='success'){
   assert.equal(data.nearest,data.seed);
   if(data.exact>=0)assert.equal(data.exact,data.seed)
  }
  output.push({mode,scene,teacher,scenario,...data})
 }
 await click('off-center',.272,.64);
 await page.mouse.move(...pt(.66,.31));
 // Use a real wheel gesture. Ensure it reached the tab even when frames land late.
 await page.mouse.wheel(0,-305);
 await page.waitForFunction(()=>document.querySelector('#home').textContent!=='1×');
 await click('zoom-point',.737,.322);
 await page.mouse.move(...pt(.34,.52));await page.mouse.down();
 await page.mouse.move(...pt(.388,.568),{steps:3});await page.mouse.up();
 await click('rotate-point',.715,.68);
 await page.mouse.move(...pt(.59,.34));await page.mouse.down({button:'right'});
 await page.mouse.move(...pt(.505,.39),{steps:2});await page.mouse.up({button:'right'});
 await page.waitForFunction(()=>document.querySelector('#cloud').dataset.render==='moving'||document.querySelector('#cloud').dataset.render==='pending');
 await page.waitForFunction(()=>document.querySelector('#cloud').dataset.render==='full');
 await click('pan-settled',.397,.221);
 assert.deepEqual(errors,[]);
 await page.close()
}
(async()=>{
 await new Promise(resolve=>server.listen(port,'127.0.0.1',resolve));
 let b;
 try{
 b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 const results=[],file='metrics/'+(process.argv[2]||'hits')+'.json';
 const stats={base:{},wave:{}};
 for(const s of (process.env.SCENES||'scan97,scan24,horse,garden,truck,bonsai,room,lounge').split(','))for(const teacher of ['sam1','sam2','dinov3','radio']){
  for(const mode of ['base','wave']){
    await run(b,mode,s,teacher,results);
    fs.writeFileSync(file,JSON.stringify(results,null,1));
    const x=results.slice(-4);
    console.log(mode,s,teacher,x.map(e=>[e.before,e.done,e.seed,e.n].join('/')).join(' '));
    for(const e of x)for(const key of ['total',e.done,e.exact>=0?'pixel':'no-pixel',e.auto?'during-pulse':'normal',e.moving?'moving':'stationary']){
      stats[mode][key]=(stats[mode][key]||0)+1
    }
  }
  const stable=({mode,before,moving,auto,...r})=>r;
  assert.deepEqual(results.slice(-4).map(stable),results.slice(-8,-4).map(stable))
 }
 console.log('PASS',stats)
 }finally{await b?.close();server.closeAllConnections();server.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
