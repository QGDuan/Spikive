'use strict';
const path=require('node:path'),fs=require('node:fs'),http=require('node:http'),os=require('node:os'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const port=Number(process.env.PORT||18836),d=process.env.R+'/'+(process.argv[2]||'alpha');
const mime={'.html':'text/html','.css':'text/css','.bin':'application/octet-stream','.js':'text/javascript','.json':'application/json'};
// Slow reference inside test pages only. The unmodified production W10.draw() renders
// selected Gaussians as red=1 and all others as black. Use its pre-normalisation buffer.
function check14(){
 const w=cloud.width,h=cloud.height,N=vertices.length/3,L=w*h,ids=result.ids;
 const dc=new Float64Array(3*N);
 for(const id of ids)dc[3*id]=1/255;
 const model0={opacity:model.opacity,sh:{levels:0,dc}},accum=new Float32Array(4*L);
 const gray=new Uint8ClampedArray(4*L),ref=new Int32Array(L);
 const cam=camera(),proj=projection12(cloud.clientWidth*cloud.clientHeight,1280000);
 W10.draw({...proj,model:model0,vertices,axes,camera:cam,pitch,yaw,frame,ids,isolated,accum,raster:gray,idbuf:ref,dominant:new Float32Array(L),buckets:new Int32Array(65536),nextDepth:new Int32Array(N)});
 const mask=visibleCache14.get(cacheKey+'|'+selection12)?.mask;
 if(!mask)throw Error('missing alpha frame '+cloud.dataset.coverage14);
 const c=semantic()?colors[semanticClass]:0x40ffc0;
 let fg=0,wrong=0,badID=0,badPixel=0,plus=0,minus=0;
 const color=new Uint8ClampedArray(4);
 for(let i=0;i<L;i++){
  const truth=+(accum[4*i]>=.5),k=4*i;
  if(accum[4*i]!==mask[i]||truth!==+(mask[i]>=.5))wrong++;
  if(ref[i]!==idbuf[i])badID++;
  if(idbuf[i]<0)continue;
  if(truth)fg++;
  const prev=!!order[idbuf[i]];
  if(truth&&!prev)plus++;
  if(!truth&&prev)minus++;
  const contribution=accum[k],blend=contribution*(isolated?.04:.58),weight=(1-contribution)*.46+contribution-blend;
  color[0]=raster[k]*weight+(c>>16)*blend;
  color[1]=raster[k+1]*weight+(c>>8&255)*blend;
  color[2]=raster[k+2]*weight+(c&255)*blend;
  color[3]=raster[k+3];
  if(color.some((q,j)=>q!==pixels.data[k+j]))badPixel++
 }
 return {scene:scene(),teacher:teacher(),camera:view(),seed:result.seed,selected:ids.length,area:L,fg,wrong,badID,badPixel,plus,minus,ms:Number(cloud.dataset.coverageMs),count:visSeq14,cache:visibleCache14.size}
}
const server=http.createServer((req,res)=>{
 try{
 const url=new URL(req.url,'http://127.0.0.1').pathname.slice(1)||'index.html';
 assert(!url.includes('..')&&!url.startsWith('/'));const file=path.join(d,url);
 const data=url==='play12.js'?Buffer.from(fs.readFileSync(file,'utf8').replace('const $=id=>document.getElementById(id);','const $=id=>document.getElementById(id);window.check14='+check14.toString()+';window.latest14=()=>[visSeq14,visibility14?.key,cloud.dataset.coverage14]')):null;
 res.writeHead(200,{'Content-Type':mime[path.extname(url)],'Content-Length':data?.length??fs.statSync(file).size});
 if(data)res.end(data);else fs.createReadStream(file).pipe(res)
 }catch(e){res.writeHead(404);res.end()}
});
async function run(b,scene,output){
 const p=await b.newPage({viewport:{width:1280,height:800},reducedMotion:'reduce'});
 const errors=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 p.on('console',m=>{if(m.type()==='warning')console.warn(m.text())});
 await p.goto('http://127.0.0.1:'+port+'/?scene='+scene+'&teacher=sam2&idx=0');
 const ready=()=>p.waitForFunction(()=>{
  const $=k=>document.getElementById(k);
  return $('state').dataset.kind==='ready'&&$('cloud').dataset.render==='full'&&!$('save').disabled&&$('cloud').dataset.coverage14==='alpha'
 },null,{timeout:6000});
 const inspect=async(name)=>{
  try{await ready()}catch(e){console.log('failed',scene,name,await p.evaluate(()=>latest14()));throw e}
  const r=await p.evaluate(()=>check14());
  console.log(scene,r.teacher,name,r.ms,r.area,r.fg,r.plus,r.minus,r.wrong,r.badID,r.badPixel);
  output.push({...r,action:name});fs.writeFileSync('metrics/coverage.json',JSON.stringify(output,null,1));
  assert.equal(r.wrong+r.badID+r.badPixel,0);
  return r
 };
 for(const t of ['sam2','sam1','sam2','dinov3','radio']){
  if(output.at(-1)?.scene===scene)await p.selectOption('#teacher',t);
  await inspect('teacher')
 }
 if(scene==='scan97'||scene==='horse'){
  // Reset first because switching teachers keeps the previous teacher's
  // camera fit. A reset can legitimately choose a different focus depth.
  await p.click('#reset');await p.waitForTimeout(60);
  const r=await inspect('fit');
  await p.click('#last');await ready();await p.waitForTimeout(120);
  assert.equal((await p.evaluate(()=>latest14()))[0],r.count);
  const box=await p.locator('#cloud').boundingBox();
  await p.mouse.move(box.x+230,box.y+240);await p.mouse.down();
  await p.mouse.move(box.x+245,box.y+258,{steps:3});await p.mouse.up();
  await p.waitForFunction(()=>document.getElementById('cloud').dataset.render!=='full');
  await inspect('rotate');
  await p.click('#reset');await p.waitForTimeout(60);
  const reset=await inspect('reset');assert.equal(reset.count,r.count+1);
  await p.click('#isolate');await p.waitForTimeout(35);
  await inspect('isolate');
  await p.click('#allCloud');await p.mouse.click(box.x+438,box.y+320);
  await p.waitForFunction(()=>latest14()[1]!=null);
  await p.selectOption('#teacher','sam2');
  const v=await inspect('cancel');assert.equal(v.teacher,'sam2');
  const view=await p.evaluate(()=>document.getElementById('view').options[1].value);
  await p.selectOption('#view',view);await p.waitForTimeout(45);
  await inspect('camera')
 }
 assert.deepEqual(errors,[]);
 await p.close()
}
(async()=>{
 await new Promise(resolve=>server.listen(port,'127.0.0.1',resolve));
 let b;
 try{
 b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 const results=[];
 for(const s of (process.env.SCENES||'scan97,horse,scan24,garden,truck,bonsai,room,lounge').split(','))await run(b,s,results);
 console.log('PASS',results.length)
 }finally{await b?.close();server.closeAllConnections();server.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
