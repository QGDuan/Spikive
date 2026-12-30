'use strict';
(()=>{
const $=id=>document.getElementById(id);
const scene=()=>$('scene').value, teacher=()=>$('teacher').value, view=()=>Number($('view').value), method=()=>$('method').value;
const pic=$('photo'),cloud=$('cloud'),ctx=pic.getContext('2d'),cctx=cloud.getContext('2d');
const photoCache=new Map(),params=new URLSearchParams(location.search),clamp=(x,l,r)=>Math.max(l,Math.min(r,x)),format=n=>n.toLocaleString('en-US');
const choices={confirm:['球谐脉冲','每个模型用自己的冻结特征学习突触和时间门。点击激活种子，邻居按方向接收脉冲。没有新激活时，传播结束。']};
let mlpBytes=null,matchingFile=null,cloudKind='rvq',wordTask=null,gate11=null;
const ownRadio=()=>teacher()==='radio';
let use28=false;
const variants28={v28:'Scale',linear:'Linear',context:'Context',reach:'Reach'};
const variant28=()=>variants28[$('decoder28').value];
const knownCloud=()=>!use28&&!!BOOT.packs[scene()+'-'+teacher()];
choices.scale=['V28 · 尺度学习','V28 以冻结的 SAM 2.1 原始向量计算突触。正负点共同决定传播，发放的高斯组成选区。特征尺度按当前三维场景的坐标计量。同拍与跨拍描述发放时的输入时序。选择 W14 可切换到旧版单点分割和实时语义。'];
const activePack=()=>BOOT.packs[scene()+'-'+teacher()];
function words11(){
 if(!wordTask)wordTask=W10read(BOOT.latent.vocabulary,'','auto').catch(e=>{wordTask=null;return {error:e.message}});
 return wordTask
}
const drawFan=initSH10(),ms10=v=>Number.isFinite(v)?(v>0?v.toFixed(2):'<0.10')+' ms':'—';
let semanticClass=0,latent,queued,shOn=true,clickAt=0,engine='';
window.PHOTO={};
let catalog={},examples={},classes={},worker,loaded=false,busy=false,photo,photoVersion=0,selected,result;
let pitch=0,yaw=0,zoom=1,panX=0,panY=0,loop,playing=false,paintScheduled=false;
let model,picks,order,labels,colors,isolated=false,epoch=0;
const camera=()=>catalog[scene()]?.find(c=>c.view===view());
const lastWave=()=>Math.max(0,(result?.waves.length||0)-1);
const count=()=>result?.waves[animation14?lastWave():Number($('wave').value)]||0;
const active=()=> (!busy||use28)&&(!!photo||scene()==='local'&&loaded);
const semantic=()=>!!semanticClass;
const px={z:1,x:0,y:0};
function status(msg,kind='ready'){
 $('state').textContent=msg;$('state').dataset.kind=kind;
 $('progress').hidden=true;$('retry').hidden=kind!=='error'
}
function ready(){
 if(point12){status('点选已记录，等待完整渲染','wait');return}
 if(use28){status('V28 · '+(count()?'已选 '+format(count()):format(model.xyz.length/3))+' 个高斯');return}
 const kind=semantic()?(scene()==='local'?'标签 · ':'预测 · ')+classes[semanticClass].zh:'三维点选';
 status(kind+' · '+format(semantic()?result.ids.length:model.xyz.length/3)+' 个高斯')
}
function enable(){
 const ok=loaded&&!busy,local=scene()==='local';
 $('import').disabled=busy||!!loadingFile||!colors;
 for(const id of ['method','example','multiHit'])$(id).disabled=!ok;
 
 $('view').disabled=!ok;$('save').disabled=!ok||!count()||pending18;$('snapshot').disabled=!ok||!active();
 $('shRender').disabled=!model?.sh||!!model?.preview;
 $('shRender').hidden=local&&!model?.sh;
 $('exportModel').disabled=!ok||local;
 $('teacher').disabled=local||!!loadingFile;
 $('isolate').disabled=!ok||!count();$('allCloud').disabled=!ok;
 $('isolate').setAttribute('aria-pressed',String(isolated));
 $('allCloud').setAttribute('aria-pressed',String(!isolated));
 for(const id of ['play','wave','last'])$(id).disabled=!ok||!lastWave();
 pic.classList.toggle('wait',!active())
}
function fail(error){
 prompts28.cancel();
 previous14=prime14=pending14=null;
 reset12();active12=-1;
 stop();loaded=false;busy=false;worker?.terminate();worker=null;
 status(error?.message||String(error),'error');enable();
 if(!photo)$('photo-load').textContent='加载失败，请重试';
 $('empty').textContent='未能加载这个场景'
}
function loadPhoto(sc,v){
 const key=sc+'_'+v;
 if(!photoCache.has(key)){
  const request=new Promise((ok,bad)=>{
   const script=document.createElement('script');
   script.src='photos/'+key+'.js';script.fetchPriority='high';
   const failed=()=>bad(new Error('无法读取照片，请重试'));
   script.onerror=failed;
   script.onload=()=>{
    const im=new Image();im.onload=()=>ok(im);im.onerror=failed;
    im.src=window.PHOTO[key];delete window.PHOTO[key];script.remove()
   };
   document.head.append(script)
  });
  request.catch(()=>photoCache.delete(key));
  photoCache.set(key,request)
 }
 return photoCache.get(key)
}
async function switchView(){
 stop();
 const stamp=++photoVersion,cam=camera(),[w,h]=cam.size;
 photo=undefined;enable();
 $('photo-load').hidden=false;$('photo-load').textContent='正在加载照片';
 pic.width=w;pic.height=h;$('photo-box').style.setProperty('--ratio',w+'/'+h);
 setCamera();photoZoom(1);
 try{
  const image=await loadPhoto(scene(),view());
  if(stamp!==photoVersion)return;
  if(image.naturalWidth!==w||image.naturalHeight!==h)throw Error('相机和照片尺寸不匹配');
  photo=image;$('photo-load').hidden=true;
  enable();paint();plot()
 }catch(e){if(stamp===photoVersion)fail(e)}
}
// Rasterize the exact camera's strongest-hit order. For every beat, order 0
// means background and positive values are the actual neuron firing order.
const original=document.createElement('canvas'),layer=original.getContext('2d',{willReadFrequently:true});
let photoFrame,initPhoto;
function paint(){
 if(!photo)return;
 const w=pic.width,h=pic.height;
 if(initPhoto!==photo){
  original.width=w;original.height=h;layer.drawImage(photo,0,0);
  photoFrame=layer.getImageData(0,0,w,h);initPhoto=photo
 }
 const map=picks?.[view()],n=count(),sem=semantic();
 if(map&&n&&$('overlay').checked){
  const img=layer.createImageData(w,h),a=img.data;a.set(photoFrame.data);
  const on=id=>id>=0&&order[id]&&order[id]<=n;
  for(let j=0;j<map.length;j++){
   const id=map[j];if(id<0)continue;
   const active=on(id),i=4*j;
   if(!active)continue;
   const outline=active&&(j<w||j>=map.length-w||j%w===0||j%w===w-1||!on(map[j-1])||!on(map[j+1])||!on(map[j-w])||!on(map[j+w]));
   const c=sem?colors[semanticClass]:0x40ffc1,blend=outline?1:sem?.65:.52;
   a[i]=a[i]*(1-blend)+(c>>16)*blend;a[i+1]=a[i+1]*(1-blend)+(c>>8&255)*blend;a[i+2]=a[i+2]*(1-blend)+(c&255)*blend
  }
  layer.putImageData(img,0,0)
 }else layer.putImageData(photoFrame,0,0);
 redrawPhoto()
}
function redrawPhoto(){
 if(!photo)return;
 const {x,y,z}=px;
 ctx.imageSmoothingEnabled=z<2;
 ctx.drawImage(original,x,y,pic.width/z,pic.height/z,0,0,pic.width,pic.height);
 if(use28&&picks)prompts28.draw(ctx,picks[view()],pic.width,pic.height,pic.width/(pic.clientWidth||600),{...px,view:view()});
 else if(selected&&selected.view===view()){
  const r=Math.max(7,Math.round(7*pic.width/(pic.clientWidth||600)));
  ctx.beginPath();ctx.arc((selected.x+.5-x)*z,(selected.y+.5-y)*z,r,0,2*Math.PI);
  ctx.fillStyle='#0759df';ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=r*.3;ctx.stroke()
 }
 $('position').textContent=selected&&selected.view===view()?'点击 ('+selected.x+', '+selected.y+')':'当前视角 · 相机 '+view()
}
function photoZoom(z,focus){
 finish14();
 const w=pic.width,h=pic.height;
 const tx=focus?.x??px.x+w/(2*px.z),ty=focus?.y??px.y+h/(2*px.z);
 const fx=focus?(tx-px.x)*px.z:w/2,fy=focus?(ty-px.y)*px.z:h/2;
 px.z=clamp(z,1,8);
 px.x=clamp(tx-fx/px.z,0,w-w/px.z);px.y=clamp(ty-fy/px.z,0,h-h/px.z);
 pic.classList.toggle('pan',px.z>1);$('home-photo').textContent=Number(px.z.toFixed(1))+'×';
 redrawPhoto()
}
function coordinates(e){
 const b=pic.getBoundingClientRect();
 return {x:clamp(Math.floor(px.x+(e.clientX-b.left)*pic.width/b.width/px.z),0,pic.width-1),
   y:clamp(Math.floor(px.y+(e.clientY-b.top)*pic.height/b.height/px.z),0,pic.height-1)}
}
let start;
pic.onpointerdown=e=>{
 if(!active()||!e.isPrimary||e.button!==0)return;
 start={id:e.pointerId,x:e.clientX,y:e.clientY,px:px.x,py:px.y,drag:false};pic.setPointerCapture(e.pointerId)
};
pic.onpointermove=e=>{
 if(!active())return;
 if(start?.id===e.pointerId){
  const dx=e.clientX-start.x,dy=e.clientY-start.y;
  if(Math.hypot(dx,dy)>5)start.drag=true;
  if(start.drag&&px.z>1){
   finish14();
   px.x=clamp(start.px-dx*pic.width/pic.clientWidth/px.z,0,pic.width-pic.width/px.z);
   px.y=clamp(start.py-dy*pic.height/pic.clientHeight/px.z,0,pic.height-pic.height/px.z);
   redrawPhoto()
  }
 }else if(e.pointerType==='mouse'){
  const pos=coordinates(e);$('position').textContent='原图 ('+pos.x+', '+pos.y+')'
 }
};
pic.onpointerup=e=>{
 if(start?.id!==e.pointerId)return;
 const click=!start.drag&&active();start=null;
 if(click){const t0=performance.now();$('example').value='custom';decode({view:view(),...coordinates(e)},t0,prompts28.choice(e))}
};
pic.onpointercancel=pic.onlostpointercapture=()=>{start=null};
pic.onpointerleave=()=>{if(!start)redrawPhoto()};
pic.onwheel=e=>{if(!active())return;e.preventDefault();photoZoom(px.z*Math.exp(-e.deltaY*.002),coordinates(e))};
$('minus-photo').onclick=()=>photoZoom(px.z/2);
$('plus-photo').onclick=()=>{
 const center=selected&&selected.view===view()&&px.z===1?selected:null;
 photoZoom(px.z*2);
 if(center){
  px.x=clamp(center.x-pic.width/2/px.z,0,pic.width-pic.width/px.z);
  px.y=clamp(center.y-pic.height/2/px.z,0,pic.height-pic.height/px.z);redrawPhoto()
 }
};
$('home-photo').onclick=()=>photoZoom(1);
$('overlay').onchange=()=>{finish14();paint();queue()};
// Project both tangent axes of each Gaussian with the local perspective Jacobian.
// Front-to-back compositing and picking use the same transmittance weights.
let vertices,frame,pixels,idbuf,clicked,axes,cacheKey='',sceneSerial=0;
let buckets,nextDepth,accum,raster,dominant,orbiting=false,settleTimer;
const bell=Float32Array.from({length:2305},(_,i)=>Math.exp(-i/512));

// The camera on the main thread stays interactive even during the exact SH pass.
// Cache immutable RGBA and strongest hit ID together. Never cache selection tints.
const frameCache12=new Map(), limit12=(navigator.deviceMemory<=4 ? 16 : 40)*1048576;
let bytes12=0, bound12=0, seq12=0, active12=-1, picture12=-1, selection12=0;
let prime14,previous14,pending14;
let drawer12, running12, failed12=false, point12, shot12, fastId12, fastRGBA12;
// The temporary moving frame is never used to pick a Gaussian or export a screenshot.
// One request in flight and one replaceable pose keep the input queue bounded.
let motionWorker13, motionDisabled13=false, motionBound13, inMotion13, queuedMotion13, preview13;
const motionOwner13=()=>[epoch,sceneSerial,isolated?selection12:0,isolated].join('/');
function stopMotion13(){
 motionWorker13?.terminate();
 motionWorker13=motionBound13=inMotion13=queuedMotion13=preview13=null
}
function failMotion13(){
 stopMotion13();motionDisabled13=true;queue()
}
function sendMotion13(job){
 const w=motionWorker13,transfer=[];
 const {owner,params}=job;
 try{
  if(motionBound13!==owner){
   const ids=isolated?result.ids:null,n=ids?ids.length:vertices.length/3;
   const stride=Math.max(1,Math.ceil(n/45000)),m=Math.ceil(n/stride);
   const xyz=new Float32Array(m*3),dirs=new Float32Array(m*6);
   const rgb=new Uint8Array(m*3),opacity=new Uint8Array(m),origin=new Int32Array(m);
   const tangent=model.iso?new Float32Array(m*6):null;
   for(let i=0,a=0;i<n;i+=stride,a++){
    const k=ids?ids[i]:i,x=3*a,y=3*k;
    origin[a]=k;opacity[a]=model.opacity[k];
    if(tangent)tangent[2*x]=model.tangent[2*y];
    for(let j=0;j<3;j++){
     xyz[x+j]=vertices[y+j];rgb[x+j]=model.rgb[y+j];
     dirs[2*x+j]=axes[2*y+j];dirs[2*x+j+3]=axes[2*y+j+3]
    }
   }
   params.compact={owner,stride,origin,vertices:xyz,axes:dirs,model:{rgb,opacity,iso:!!tangent,tangent}};
   transfer.push(origin.buffer,xyz.buffer,dirs.buffer,rgb.buffer,opacity.buffer);
   if(tangent)transfer.push(tangent.buffer);
   motionBound13=owner
  }
  inMotion13=job;w.postMessage(params,transfer)
 }catch(e){failMotion13()}
}
function moving13(proj,key,pending){
 const owner=motionOwner13();
 if(motionDisabled13)return null;
 const current=preview13?.owner===owner&&preview13.w===proj.w&&preview13.h===proj.h?preview13:null;
 if(!orbiting&&!pending)return current?.key===key?current:null;
 if(!motionWorker13){
  try{
   const w=new Worker('time12draw.js');motionWorker13=w;
   w.onerror=e=>{if(w===motionWorker13){e.preventDefault();failMotion13()}};
   w.onmessage=({data})=>{
    if(w!==motionWorker13||!inMotion13)return;
    const job=inMotion13;inMotion13=null;
    if(data.error||data.idbuf?.length!==job.params.w*job.params.h||data.raster?.length!==4*job.params.w*job.params.h){
     failMotion13();return
    }
    if(job.owner===motionOwner13()&&active12===epoch){
     preview13={owner:job.owner,key:job.key,w:job.params.w,h:job.params.h,rgba:data.raster,ids:data.idbuf};
     if(orbiting||job.pending)queue()
    }
    const next=queuedMotion13;queuedMotion13=null;
    if((orbiting||next?.pending)&&next?.owner===motionOwner13()&&next.key!==job.key)sendMotion13(next)
   }
  }catch(e){failMotion13();return null}
 }
 if(current?.key===key||inMotion13?.key===key)queuedMotion13=null;
 else{
  const job={owner,key,pending,params:{motion:true,owner,...proj,frame,yaw,pitch}};
  if(!inMotion13)sendMotion13(job);else queuedMotion13=job
 }
 return current
}

// The immutable colour frame and strongest contributor IDs remain independent
// from this result. A single worker and at most three Float32 coverage planes.
const visibleCache14=new Map();
let visibility14,visSeq14=0,noCoverage14=false;
function cancelCoverage14(reset=false){
 if(reset)visibleCache14.clear();
 if(visibility14||reset){
  clearTimeout(visibility14?.timer);
  try{drawer12?.postMessage({coverage14:'cancel'})}catch{}
  visibility14=null
 }
}
function acceptCoverage14(msg){
 if(!visibility14||msg.seq!==visibility14.seq)return;
 const job=visibility14;
 clearTimeout(job.timer);visibility14=null;
 if(msg.error||msg.mask?.length!==job.area){
  noCoverage14=true;
  console.warn('Using strongest Gaussian for selection display',msg.error||'coverage frame incomplete')
 }else if(job.epoch===epoch&&job.selection===selection12&&job.pose===viewKey12()){
  visibleCache14.set(job.key,{mask:msg.mask,ms:msg.ms.toFixed(2)});
  if(visibleCache14.size>3)visibleCache14.delete(visibleCache14.keys().next().value);
  cloud.dataset.coverageMs=msg.ms.toFixed(2)
 }
 if(!animation14||shot12)queue()
}
function visibleMask14(proj,key,exact,n){
 const eligible=result&&model.sh&&n===result.ids.length&&n&&!busy;
 const token=key+'|'+selection12;
 if(visibility14&&(!eligible||token!==visibility14.key||!exact))cancelCoverage14();
 if(!eligible||!exact||noCoverage14){
  cloud.dataset.coverage14=noCoverage14?'fallback':'dominant';return null
 }
 const cached=visibleCache14.get(token);
 if(cached){
  cloud.dataset.coverage14=animation14?'wave':'alpha';
  cloud.dataset.coverageMs=cached.ms;
  return animation14?null:cached.mask
 }
 cloud.dataset.coverage14='pending';
 if(visibility14||running12||!drawer12)return null;
 const serial=sceneSerial,seq=++visSeq14;
 const same=bound12===(scene()==='local'?-serial:serial);
 const job=visibility14={seq,epoch,pose:viewKey12(),selection:selection12,key:token,area:proj.w*proj.h};
 try{
  const ids=result.ids.slice();
  const bind=same?null:{vertices,axes,camera:camera(),opacity:model.opacity};
  drawer12.postMessage({...proj,seq,serial,coverage14:'begin',bind,frame,yaw,pitch,ids,isolated},[ids.buffer]);
  // Offline clients may still have a renderer without the optional worker.
  job.timer=setTimeout(()=>{
   if(job===visibility14){cancelCoverage14();noCoverage14=true;queue()}
  },3500)
 }catch(e){acceptCoverage14({seq,error:e.message})}
 return null
}

function reset12(){
 cancelCoverage14(true);
 finish14();
 stopMotion13();
 point12=shot12=null;clicked=null;pointers.clear();clearTimeout(settleTimer);orbiting=false;
 cloud.dataset.render='empty';
 // Local files have no reusable identity outside their own lifetime.
 for(const [key,box] of frameCache12)if(key.startsWith('ply')){
  bytes12-=box.bytes;frameCache12.delete(key)
 }
 if(drawer12&&(running12||bound12<0)){drawer12.terminate();running12=drawer12=null;bound12=0}
}
function fail12(error){
 cancelCoverage14(true);
 // Offline workers or very large local PLYs may exceed the browser's worker budget.
 // Preserve the original renderer for this tab on failure.
 console.warn('SH render worker unavailable',error?.message||error);
 failed12=true;drawer12?.terminate();drawer12=running12=null;bound12=0;queue()
}
function worker12(){
 if(failed12||drawer12)return;
 try{
  const thread=new Worker('time12draw.js');drawer12=thread;thread.postMessage({start:true});
  thread.onerror=e=>{if(drawer12===thread){e.preventDefault();fail12(e)}};
  thread.onmessage=({data})=>{
   if(data.coverage14){if(thread===drawer12)acceptCoverage14(data);return}
   if(thread!==drawer12 || data.seq!==running12?.seq)return;
   const job=running12;running12=null;
   if(data.error){fail12(data.error);return}
   if(job.epoch===epoch && job.serial===sceneSerial && active12===epoch){
    const {idbuf:ids,raster:rgba}=data;
    if(ids.length!==job.area||rgba.length!==4*job.area){fail12('unexpected frame dimensions');return}
    const bytes=ids.byteLength+rgba.byteLength;
    frameCache12.set(job.key,{ids,rgba,bytes});
    bytes12+=bytes;
    while((bytes12>limit12||frameCache12.size>10)&&frameCache12.size>1){
     const oldest=frameCache12.keys().next().value;
     bytes12-=frameCache12.get(oldest).bytes;frameCache12.delete(oldest)
    }
    cloud.dataset.drawMs=data.drawMs.toFixed(2)
   }
   // Re-evaluate the current pose. A completed older job can never paint by itself.
   queue()
  }
 }catch(e){fail12(e)}
}
function viewKey12(){
 return [epoch,scene(),teacher(),view(),shOn,isolated,isolated?selection12:0,
    pitch,yaw,zoom,panX,panY,cloud.clientWidth,cloud.clientHeight].join('/')
}
function projection12(area,limit){
 const dpr=Math.min(1.7,window.devicePixelRatio||1,Math.sqrt(limit/area));
 const w=Math.round(cloud.clientWidth*dpr),h=Math.round(cloud.clientHeight*dpr);
 const {K,size}=camera(),f=frame.f?frame.f*Math.min(w,h):K[0]*Math.min(w/size[0],h/size[1]);
 return {w,h,dpr,focal:f*zoom,dx0:w*(.5+panX),dy0:h*(.5+panY),size:3}
}
function getFrame12(proj,key){
 const found=frameCache12.get(key);
 if(found){
  frameCache12.delete(key);frameCache12.set(key,found);
  if(cacheKey!==key)performance.mark('gsn-render-commit');
  return found
 }
 if(!running12){
  worker12();
  if(!drawer12)return null;
  const serial=sceneSerial,seq=++seq12;
  const identity=scene()==='local'?-serial:serial;
   const primed=bound12!==identity&&prime14?.serial===serial?prime14.data:null;
  const bind=bound12===identity?null:primed||{vertices,axes,camera:camera(),model:{sh:model.sh,opacity:model.opacity}};
  const transfer=primed?[bind.vertices.buffer,bind.axes.buffer,bind.model.sh.dc.buffer,bind.model.sh.books.buffer,bind.model.sh.codes.buffer,bind.model.opacity.buffer]:[];
  prime14=null;
  running12={seq,epoch,serial,key,area:proj.w*proj.h};
  try{
   drawer12.postMessage({...proj,serial,seq,bind,frame,yaw,pitch,shOn,isolated,ids:isolated?result.ids:null},transfer);
   bound12=identity
  }catch(e){fail12(e)}
 }
 return null
}
function setCamera(keep=false,initial=null,render=null){
 if(!model)return;
 active12=epoch;
 const {R,T}=camera(),{xyz,tangent}=model,n=xyz.length/3;
 buckets=new Int32Array(65536);nextDepth=new Int32Array(n);sceneSerial++;
 prime14=null;
 if(initial?.view===view()&&initial.vertices.length===3*n&&initial.axes.length===6*n){
  vertices=initial.vertices;axes=initial.axes;
  if(render)prime14={serial:sceneSerial,data:render};
  if(keep&&frame)queue();else pose();
  return
 }
 vertices=new Float32Array(3*n);axes=new Float32Array(6*n);
 const [r0,r1,r2,r3,r4,r5,r6,r7,r8]=R, [tx,ty,tz]=T;
 for(let i=0;i<n;i++){
  const j=3*i,x=xyz[j],y=xyz[j+1],z=xyz[j+2];
  vertices[j]=r0*x+r1*y+r2*z+tx;
  vertices[j+1]=r3*x+r4*y+r5*z+ty;
  vertices[j+2]=r6*x+r7*y+r8*z+tz;
  const k=6*i;
  for(let a=k;a<k+6;a+=3){
   const b=tangent[a],c=tangent[a+1],e=tangent[a+2];
   axes[a]=r0*b+r1*c+r2*e;
   axes[a+1]=r3*b+r4*c+r5*e;
   axes[a+2]=r6*b+r7*c+r8*e
  }
 }
 if(keep&&frame)queue();else pose()
}
function fit(){
 if(!vertices)return;
 const cam=camera(),[w,h]=cam.size,[fx,fy,cx,cy]=cam.K;
 if(isolated&&result?.ids.length){
  const ids=result.ids,m=Math.min(ids.length,10000),step=ids.length/m,p=new Float32Array(m);
  const center=[];
  for(let a=0;a<3;a++){
   for(let i=0;i<m;i++)p[i]=vertices[3*ids[Math.floor(i*step)]+a];
   center.push(p.sort()[m>>1])
  }
  const [x,y,z]=center;
  for(let i=0;i<m;i++){
   const k=3*ids[Math.floor(i*step)];
   p[i]=Math.hypot(vertices[k]-x,vertices[k+1]-y,vertices[k+2]-z)
  }
  const radius=p.sort()[Math.floor(.98*(m-1))]||p.at(-1)||Math.fround(Math.hypot(...axes.subarray(6*ids[0],6*ids[0]+3)))||.01;
  frame={x,y,z,d:radius*3.8,f:1.53}
 }else{
  const depth=[];
  for(let k=0;k<vertices.length;k+=3*Math.max(1,Math.floor(vertices.length/30000))){
   const z=vertices[k+2];
   if(z>0&&Math.abs(fx*vertices[k]/z+cx-w/2)<w*.38&&Math.abs(fy*vertices[k+1]/z+cy-h/2)<h*.38)depth.push(z)
  }
  const z=depth.sort((a,b)=>a-b)[depth.length>>1]||1;
  frame={x:0,y:0,z,d:z}
 }
}
function pose(){
 finish14();
 if(!model)return;
 fit();pitch=yaw=panX=panY=0;magnify(1)
}
function drawSplats(w,h,focal,dx0,dy0,size,quick){
 if(!quick&&model.sh){
  const renderModel=shOn?model:{...model,sh:{...model.sh,levels:0}};
  return W10.draw({w,h,focal,dx0,dy0,size,frame,yaw,pitch,model:renderModel,isolated,ids:result?.ids,vertices,axes,buckets,nextDepth,dominant,accum,idbuf,raster,camera:camera()})
 }
 const cs=Math.cos(yaw),sn=Math.sin(yaw),ct=Math.cos(pitch),st=Math.sin(pitch);
 const ca=st*sn,cb=st*cs,cc=ct*sn,cd=ct*cs;
 const {x:X,y:Y,z:Z,d}=frame,near=.015*d,ids=isolated?result.ids:null;
 const {rgb,opacity}=model,len=isolated?ids.length:vertices.length/3;
 const cap=Math.max(8,Math.min(w,h)*(quick?.028:.045)),minVar=.31;
 // Stable thinning is limited to camera motion. Stop or click restores all vertices.
 const stride=quick?Math.max(1,Math.ceil(len/45000)):1;
 const fscale=size/3*(quick?Math.pow(stride,.33):1),clip=cap*3;
 buckets.fill(-1);dominant.fill(0);accum.fill(0);idbuf.fill(-1);
 for(let k=0;k<len;k+=stride){
  const i=isolated?ids[k]:k,j=3*i;
  const x=vertices[j]-X,y=vertices[j+1]-Y,z=vertices[j+2]-Z;
  const depth=-cc*x+st*y+cd*z+d;
  if(depth<near)continue;
  const focalInv=focal/depth;
  const dx=dx0+focalInv*(cs*x+sn*z),dy=dy0+focalInv*(ca*x+ct*y-cb*z);
  if(dx<-clip||dx>=w+clip||dy<-clip||dy>=h+clip)continue;
  const bucket=Math.min(65535,(depth/(depth+d)*65536)|0);
  nextDepth[i]=buckets[bucket];buckets[bucket]=i
 }
 for(let b=0;b<buckets.length;b++)for(let i=buckets[b];i>=0;i=nextDepth[i]){
  const j=i*3,k=i*6,x=vertices[j]-X,y=vertices[j+1]-Y,z=vertices[j+2]-Z;
  const depth=-cc*x+st*y+cd*z+d;
  const nx=(cs*x+sn*z)/depth,ny=(ca*x+ct*y-cb*z)/depth;
  const dx=dx0+focal*nx,dy=dy0+focal*ny,s=focal*fscale/depth;
  const ax=axes[k],ay=axes[k+1],az=axes[k+2],bx=axes[k+3],by=axes[k+4],bz=axes[k+5];
  const aD=-cc*ax+st*ay+cd*az,bD=-cc*bx+st*by+cd*bz;
  let u=s*(cs*ax+sn*az-nx*aD),v=s*(ca*ax+ct*ay-cb*az-ny*aD);
  let p=s*(cs*bx+sn*bz-nx*bD),q=s*(ca*bx+ct*by-cb*bz-ny*bD);
  if(model.iso){u=q=model.tangent[k]*s;v=p=0}
  const lenA=u*u+v*v,lenB=p*p+q*q;
  if(lenA>cap*cap){const r=cap/Math.sqrt(lenA);u*=r;v*=r}
  if(lenB>cap*cap){const r=cap/Math.sqrt(lenB);p*=r;q*=r}
  const xx=u*u+p*p+minVar,yy=v*v+q*q+minVar,xy=u*v+p*q;
  const inv=1/(xx*yy-xy*xy),alpha=opacity[i]/255,tmax=quick?5:9;
  const dyMax=Math.sqrt(tmax*yy);
  const ylo=Math.max(0,Math.ceil(dy-dyMax)),yhi=Math.min(h-1,Math.floor(dy+dyMax));
  const r=rgb[j],g=rgb[j+1],blue=rgb[j+2],sx=yy*inv;
  for(let y=ylo;y<=yhi;y++){
   const diff=y-dy,ty=diff*diff/yy;
   const fx=dx+xy*diff/yy,rx=Math.sqrt((tmax-ty)/sx);
   const lo=Math.max(0,Math.ceil(fx-rx)),hi=Math.min(w-1,Math.floor(fx+rx));
   for(let x=lo;x<=hi;x++){
    const loc=y*w+x,offset=loc*4,w0=1-accum[offset+3];
    if(w0<.003)continue;
    const alphaAt=alpha*bell[(256*(ty+(x-fx)*(x-fx)*sx))|0];
    if(alphaAt<.003)continue;
    const mass=alphaAt*w0;
    accum[offset]+=mass*r;accum[offset+1]+=mass*g;accum[offset+2]+=mass*blue;accum[offset+3]+=mass;
    if(mass>dominant[loc]){idbuf[loc]=i;dominant[loc]=mass}
   }
  }
 }
 for(let j=0;j<raster.length;j+=4){
  const a=accum[j+3],norm=a>0?1/a:0;
  raster[j]=accum[j]*norm;raster[j+1]=accum[j+1]*norm;raster[j+2]=accum[j+2]*norm;raster[j+3]=a*255
 }
}
function plot(){
 if(!model||!vertices||!frame){clearFront14();cctx.clearRect(0,0,cloud.width,cloud.height);return}
 if(active12!==epoch)return;
 const area=cloud.clientWidth*cloud.clientHeight;
 if(!area)return;
 const full=projection12(area,model.preview?330000:1280000);
 const {x,y,z,d,f}=frame;
 const owner=scene()==='local'?'ply'+epoch:[scene(),teacher(),activePack()?.plySha,cloudKind].join(':');
 const key=[owner,view(),shOn,full.w,full.h,isolated?selection12:0,pitch,yaw,zoom,panX,panY,
    full.size,x,y,z,d,f,model.preview?'preview':'full'].join('/');
 const async12=!failed12&&!orbiting&&!model.preview&&!!model.sh;
 const exact=async12?getFrame12(full,key):null;
 const pending=async12&&!exact&&!failed12,quick=orbiting||pending;
 const {w,h,dpr,focal,dx0,dy0,size}=quick?projection12(area,130000):full;
 if(!w||!h)return;
 const desired=quick?'fast/'+sceneSerial+'/'+key:key;
 const motion=quick?moving13({w,h,focal,dx0,dy0,size},desired,pending):null;
 if(quick&&!motion&&!motionDisabled13){
  cloud.dataset.render=orbiting?'moving':'pending';return
 }
 if(cloud.width!==w||cloud.height!==h||!pixels){
  cloud.width=w;cloud.height=h;pixels=cctx.createImageData(w,h);cacheKey=''
 }
 const n=count(),sem=semantic(),color=pixels.data;
 const drawKey=motion?.key||desired;
 if(motion){
  raster=motion.rgba;idbuf=motion.ids
 }else if(exact){
  raster=exact.rgba;idbuf=exact.ids
 }else if(cacheKey!==drawKey||!idbuf){
  if(!fastId12||fastId12.length!==w*h){
   accum=new Float32Array(w*h*4);fastId12=new Int32Array(w*h);
   dominant=new Float32Array(w*h);fastRGBA12=new Uint8ClampedArray(w*h*4)
  }
  raster=fastRGBA12;idbuf=fastId12;
  drawSplats(w,h,focal,dx0,dy0,size,quick)
 }
 cacheKey=drawKey;
 const coverage=visibleMask14(full,key,exact,n);
 color.set(raster);
 if(n)for(let k=0;k<idbuf.length;k++){
  const id=idbuf[k];if(id<0)continue;
  const i=k*4,c=sem?colors[semanticClass]:0x40ffc0;
  // Linear colour interpolation between background dimming and the selected
  // tint. The 0.5 coverage isocontour is halfway between these exact colours.
  const f=coverage?coverage[k]:order[id]&&order[id]<=n?1:0;
  const blend=f*(isolated?.04:.58),wt=(1-f)*.46+f-blend;
  color[i]=raster[i]*wt+(c>>16)*blend;color[i+1]=raster[i+1]*wt+(c>>8&255)*blend;color[i+2]=raster[i+2]*wt+(c&255)*blend;
  if(quick&&f)color[i+3]=Math.max(raster[i+3],232)
 }
 cctx.putImageData(pixels,0,0);$('empty').hidden=true
 // Draw the actual clicked Gaussian only while this view sees it.
 const pinned=result?.seed;
 if(use28&&!quick&&!model.preview)prompts28.draw(cctx,idbuf,w,h,dpr);
 else if(n&&pinned!=null&&!quick){
  const i=idbuf.indexOf(pinned);
  if(i>=0){
   let x=0,y=0,m=0;
   for(let k=i;k>=0;k=idbuf.indexOf(pinned,k+1)){
    x+=k%w;y+=Math.floor(k/w);m++
   }
   cctx.beginPath();cctx.arc(x/m+.5,y/m+.5,5*dpr,0,Math.PI*2);
   cctx.fillStyle='#0759df';cctx.fill();cctx.lineWidth=2*dpr;cctx.strokeStyle='#f6fbff';cctx.stroke()
  }
 }
 cloud.dataset.render=orbiting?'moving':model.preview?'preview':pending?'pending':'full';
 const complete=!quick&&!model.preview;frameStamp18=complete?viewKey12():'';
 if(!complete)clearFront14();
 if(complete&&!animation14&&result&&Number($('wave').value)<lastWave())front14(Number($('wave').value));
 if(complete&&picture12!==epoch){picture12=epoch;performance.mark('gsn-full')}
 if(point12){
  if(point12.pose!==viewKey12()){
   point12=null;if(loaded&&!busy)ready()
  }else if(complete&&(!busy||use28)&&loaded){
   const p=point12;point12=null;pick12(p)
  }
 }
 if(shot12){
  if(shot12!==viewKey12())shot12=null;
  else if(complete&&cloud.dataset.coverage14!=='pending'){shot12=null;capture12()}
 }
}
function move(){
 cancelCoverage14();
 finish14();
 orbiting=true;clearTimeout(settleTimer);
 settleTimer=setTimeout(()=>{orbiting=false;queue()},85)
}
function queue(){
 if(paintScheduled)return;
 paintScheduled=true;requestAnimationFrame(()=>{paintScheduled=false;plot()})
}
function magnify(z,e){
 finish14();
 const prev=zoom;zoom=clamp(z,.08,24);
 if(e){
  const b=cloud.getBoundingClientRect();
  panX+=((e.clientX-b.left)/b.width-.5-panX)*(1-zoom/prev);
  panY+=((e.clientY-b.top)/b.height-.5-panY)*(1-zoom/prev)
 }
 $('home').textContent=Number(zoom.toFixed(2))+'×';queue()
}
function click3d(e){
 const shot=performance.now();finish14();
 if(!model||busy&&!use28)return;
 clearTimeout(settleTimer);orbiting=false;
 const b=cloud.getBoundingClientRect();
 point12={u:(e.clientX-b.left)/b.width,v:(e.clientY-b.top)/b.height,pose:viewKey12(),shot,mode:prompts28.choice(e)};
 queued=null;
 // A valid ID buffer already contains the answer for this pose. Dragging, a
 // scene switch, isolation or a resolution change invalidates the stamp.
 if(loaded&&active12===epoch&&frameStamp18===point12.pose&&cloud.dataset.render==='full'&&idbuf&&idbuf.length===cloud.width*cloud.height){
   const p=point12;point12=null;pick12(p);return
 }
 plot();
 if(point12)status('点选已记录，等待完整渲染','wait')
}
function pick12({u,v,shot,repick=false,mode='single'}){
 const w=cloud.width,h=cloud.height;
 const x=Math.floor(u*w),y=Math.floor(v*h);
 let seed=-1,dist=49;
 for(let v=Math.max(0,y-6);v<=Math.min(h-1,y+6);v++)for(let u=Math.max(0,x-6);u<=Math.min(w-1,x+6);u++){
  const d=(x-u)**2+(y-v)**2;
  if(d<dist&&idbuf[v*w+u]>=0){dist=d;seed=idbuf[v*w+u]}
 }
 if(seed<0){status('未命中高斯，请点击可见表面');return}
 $('example').value='custom';
 const screen={u,v,view:view(),frame:{...frame},pitch,yaw,zoom,panX,panY};
 decode({seed,screen,repick},shot,mode)
}
const pointers=new Map();
function distance(){
 const p=[...pointers.values()];return Math.max(1,Math.hypot(p[1][0]-p[0][0],p[1][1]-p[0][1]))
}
cloud.oncontextmenu=e=>e.preventDefault();
cloud.onpointerdown=e=>{
 if(!model||![0,1,2].includes(e.button))return;
 cloud.setPointerCapture(e.pointerId);pointers.set(e.pointerId,[e.clientX,e.clientY]);
 clicked=pointers.size===1?{x:e.clientX,y:e.clientY,drag:e.button!==0,pan:e.button!==0||e.shiftKey}:null
};
cloud.onpointermove=e=>{
 const p=pointers.get(e.pointerId);if(!p)return;
 const pinch=pointers.size===2?distance():0;
 const dx=e.clientX-p[0],dy=e.clientY-p[1];
 if(clicked&&!clicked.drag){
  if(Math.hypot(e.clientX-clicked.x,e.clientY-clicked.y)<4)return;
  clicked.drag=true
 }
 pointers.set(e.pointerId,[e.clientX,e.clientY]);
 move();
 if(pinch)magnify(zoom*distance()/pinch);
 else if(pointers.size===1){
  if(clicked?.pan){panX+=dx/cloud.clientWidth;panY+=dy/cloud.clientHeight}
  else{yaw+=dx*.006;pitch-=dy*.006}
  queue()
 }
};
cloud.onpointerup=e=>{
 if(!pointers.delete(e.pointerId))return;
 if(clicked&&!clicked.drag)click3d(e);
 clicked=null
};
cloud.onlostpointercapture=cloud.onpointercancel=e=>{pointers.delete(e.pointerId);clicked=null};
cloud.onwheel=e=>{e.preventDefault();move();magnify(zoom*Math.exp(-e.deltaY*.0017),e)};
$('plus').onclick=()=>magnify(zoom*1.33);$('minus').onclick=()=>magnify(zoom/1.33);
$('reset').onclick=pose;$('home').onclick=()=>{panX=panY=0;magnify(1)};
$('shRender').onclick=()=>{
 finish14();
 shOn=!shOn;$('shRender').textContent=shOn?'SH 3':'SH 0';$('shRender').setAttribute('aria-pressed',String(shOn));queue()
};
window.addEventListener('resize',()=>{finish14();queue();redrawPhoto()});
if(window.ResizeObserver)new ResizeObserver(queue).observe(cloud);
// Compositing layers only. The final selection, strongest-hit IDs, camera image,
// source appearance and decoder never receive a preview colour or a partial result.
let animation14=null,mark14=null;
function clearFront14(){
 if(!mark14)return;
 for(const layer of mark14.layers)layer.el.remove();
 mark14=null
}
function finish14(){
 const job=animation14;animation14=null;
 if(job){
  cancelAnimationFrame(job.request);
  if(result===job.data){
   $('wave').value=String(lastWave());
   label14(lastWave());queue()
  }
 }
 clearFront14()
}
function label14(t){
 const label=$('wave-count');
 label.textContent='第 '+t+' / '+lastWave()+' 拍';
 $('wave').setAttribute('aria-valuetext',label.textContent)
}
function layer14(target,map,background,ranks,length){
 const w=target.width,h=target.height;
 if(!map||map.length!==w*h||background?.length!==4*w*h)return null;
 const inPhoto=target===pic,el=document.createElement('canvas');
 el.width=w;el.height=h;el.setAttribute('aria-hidden','true');
 el.dataset.waveLayer=inPhoto?'photo':'cloud';
 const z=inPhoto?px.z:1;
 el.style.cssText='position:absolute;pointer-events:none;left:'+(inPhoto?-100*px.x*z/w:0)+'%;top:'+(inPhoto?-100*px.y*z/h:0)+'%;width:'+100*z+'%;height:'+100*z+'%;';
 const g=el.getContext('2d'),buf=g.createImageData(w,h),a=buf.data;
 // Bucket visible pixels by the actual first firing time, in one pass.
 const head=new Int32Array(length).fill(-1),next=new Int32Array(map.length);
 const shade=inPhoto?1:.46;
 let x0=w,y0=h,x1=-1,y1=-1;
 for(let i=0;i<map.length;i++){
  const id=map[i];if(id<0)continue;
  const j=order[id];if(!j)continue;
  const beat=ranks[j],p=4*i;
  next[i]=head[beat];head[beat]=i;
  const x=i%w,y=(i/w)|0;
  if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;
  a[p]=background[p]*shade;a[p+1]=background[p+1]*shade;a[p+2]=background[p+2]*shade;a[p+3]=255
 }
 if(x1<0)return null;
 target.after(el);
 function tint(t,newest){
  for(let i=head[t];i>=0;i=next[i]){
   const p=4*i;
   if(newest){a[p]=255;a[p+1]=188;a[p+2]=78}
   else{a[p]=3+.32*background[p];a[p+1]=139+.48*background[p+1];a[p+2]=102+.49*background[p+2]}
  }
 }
 let prior=-1;
 function step(t){
  if(t===prior)return;
  if(t<prior)throw Error('wave order');
  for(let q=Math.max(0,prior);q<t;q++)tint(q,false);
  tint(t,true);prior=t;
  el.dataset.beat=String(t);
  g.putImageData(buf,0,0,x0,y0,x1-x0+1,y1-y0+1)
 }
 return {el,step}
}
function front14(t){
 if(!result||t>=lastWave()||cloud.dataset.render!=='full'){clearFront14();return}
 const key=[viewKey12(),cacheKey,px.x,px.y,px.z,$('overlay').checked,!!photo].join('#');
 if(!mark14||key!==mark14.key||mark14.result!==result||t<mark14.step){
  clearFront14();
  const {waves,ids}=result;
  const ranks=new Uint32Array(ids.length+1);
  for(let j=0;j<waves.length;j++)ranks.fill(j,(waves[j-1]||0)+1,waves[j]+1);
  const layers=[layer14(cloud,idbuf,raster,ranks,waves.length)];
  if(photo&&initPhoto===photo&&$('overlay').checked)layers.push(layer14(pic,picks?.[view()],photoFrame.data,ranks,waves.length));
  mark14={key,result,layers:layers.filter(Boolean),step:-1}
 }
 mark14.step=t;
 for(const layer of mark14.layers)layer.step(t)
}
function pulse14(data){
 if(data.waves.length<2||matchMedia('(prefers-reduced-motion: reduce)').matches)return;
 const job={epoch,data,pose:viewKey12(),start:0,request:0};animation14=job;
 const n=data.waves.length;
 function go(now){
  if(animation14!==job)return;
  if(result!==data||job.epoch!==epoch||job.pose!==viewKey12()||orbiting)return finish14();
  if(cloud.dataset.render==='full'){
   if(!job.start)job.start=now;
   const t=Math.min(n-1,Math.floor(Math.max(0,now-job.start)*n/1400));
   if(t>=n-1)return finish14();
   if(t!==job.step){
    job.step=t;$('wave').value=String(t);label14(t);front14(t)
   }
  }
  job.request=requestAnimationFrame(go)
 }
 job.request=requestAnimationFrame(go)
}

function stop(){finish14();clearTimeout(loop);playing=false;$('play').textContent='逐拍播放'}
function show(t){
 $('wave').value=String(t);$('wave-count').textContent=result?.ids.length?'第 '+t+' / '+lastWave()+' 拍':'第 — 拍';
 $('count').textContent=result?format(count()):'—';
 $('wave').setAttribute('aria-valuetext',$('wave-count').textContent);
 if(t>=lastWave())clearFront14();
 paint();queue()
}
$('wave').oninput=()=>{const t=Number($('wave').value);stop();show(t)};
$('last').onclick=()=>{stop();show(lastWave())};
$('play').onclick=()=>{
 if(playing){stop();queue();return}
 if(animation14)finish14();
 playing=true;$('play').textContent='暂停播放';
 let t=Number($('wave').value);if(t===lastWave())t=0;
 function play(){
  if(!playing)return;
  show(t);
  if(t<lastWave()){t++;loop=setTimeout(play,clamp(3200/lastWave(),55,260))}
  else stop()
 }
 play()
};
function clear(retain=false){
 if(!retain)prompts28.reset();
 cancelCoverage14();visibleCache14.clear();
 resetReadout();stop();result=null;order?.fill(0);selected=null;
 $('seed').textContent='';$('ms').textContent='—';$('wave').max='1';
 show(0);enable()
}
function setResult(data){
 cancelCoverage14();visibleCache14.clear();
 selection12++;
 result=data;order.fill(0);
 for(let i=0;i<data.ids.length;i++)order[data.ids[i]]=i+1;
 $('wave').max=String(lastWave()||1);
 $('ms').textContent=ms10(data.ms);
 show(lastWave());enable();ready()
}
function decode(point,shot=performance.now(),mode='single'){
 if(queuedTime18?.point===point)shot=queuedTime18.shot;
 if(queuedTime18?.point===point)mode=queuedTime18.mode;
 queuedTime18=null;
 point12=null;
 if(!point||busy&&!use28)return;
 if(!loaded){queued=point;queuedTime18={point,shot,mode};status('已记录点选，正在载入传播图','wait');return}
 const seed=point.seed??picks[point.view][point.y*catalog[scene()].find(c=>c.view===point.view).size[0]+point.x];
 if(seed<0){status('射线未命中，请点击可见表面');return}
 if(use28){prompts28.input(seed,point,mode,shot);return}
 const picked=performance.now();
 resetReadout();
 clickAt=shot;stop();selected=point;busy=true;enable();
 flight18={shot,pick:picked-shot,send:performance.now(),key:scene()+'-'+teacher()};
 $('description').textContent=choices[method()][1];status('正在传播','wait');
 worker.postMessage({type:'click',method:method(),multi:$('multiHit').checked&&point.view!==undefined,teacher:teacher(),seed,...point})
}
function answer(data){
 const arrived=performance.now();
 if(!busy||data.teacher!==teacher())return;
 if(!data.ids.length||data.waves[0]!==1||data.waves.at(-1)!==data.ids.length)throw Error('未收到有效的传播结果');
 busy=false;
 if(flight18&&flight18.key===scene()+'-'+teacher()&&knownCloud()&&!labels){
   data.clock18={...flight18,arrived};
   const m=Heads18[flight18.key],net=prepared18.get(m?.sha);
   // Classification is per event. The map, queue and renderer own no class scores.
   if(net&&$('name18').checked&&m.model===teacher()&&m.source===activePack().featureSha&&m.field===activePack().sha&&m.n===model.xyz.length/3){
     try{
       data.live18=net.forward(data.pooled);
       data.clock18.finished=performance.now()
     }catch{}
   }
 }
 flight18=null;
 $('seed').textContent=(selected.view===undefined?'三维':'相机 '+selected.view+' · ('+selected.x+', '+selected.y+')')+' · 种子 '+data.seed;
 setResult(data);describe(data);
 const started=clickAt;
 if(scene()!=='local')requestAnimationFrame(()=>{
  if(data!==result||busy)return;
  $('trace').dataset.display=String(performance.now()-started);
  $('trace').title='从发出点击到首帧提交绘制 '+ms10(performance.now()-started);
 });
 if(isolated)pose();
 pulse14(data)
}
function replay(){
 const ex=examples[scene()].find(z=>z.idx===Number($('example').value));
 if(!ex)return;
 if(view()!==ex.src){$('view').value=String(ex.src);switchView()}
 decode({view:ex.src,x:ex.x,y:ex.y})
}
// Only the selected 3D component reaches the semantic matcher. No full-scene label map.

function resetReadout(){
 Spine28.preview();
 semanticClass=0;drawFan();
 $('pulseMs').textContent=$('rate').textContent=$('semMs').textContent='—';
 $('trace').textContent=$('ranking').textContent='';
 $('projectionName').hidden=!knownCloud();$('semBox').hidden=!labels&&!knownCloud();
 sequence18++;pending18=false;
 $('ranking').title='';$('semMs').title='';
 $('className').textContent='点选识别类别';
 $('evidence').textContent=labels?'按所选高斯的文件标签统计':'';
 ready18();
 $('exportFeature').hidden=!knownCloud()||!records.length;
 if(records.length)$('exportFeature').lastElementChild.textContent='导出记录 · '+records.length
}
const logKey='gsn.3d.clicks.isolated.17';
let records=[];
try{
 const end=Number(localStorage.getItem(logKey+'.total'))||0;
 for(let n=Math.max(0,end-100);n<end;n++){
  const rec=JSON.parse(localStorage.getItem(logKey+'.'+(n%100))||'null');
  if(rec?.teacher&&[32,1536].includes(rec.feature?.length))records.push(rec)
 }
}catch{}
$('exportFeature').onclick=()=>download(new Blob([JSON.stringify(records)],{type:'application/json'}),'json');
function describe(data){
 if(data.v28){
  const dt=data.propagate_ms??data.ms,rate=dt>0?(data.ids.length-data.waves[0])*1000/dt:null;
  $('pulseMs').textContent=ms10(dt);
  $('pulseMs').title=data.propagate_ms==null?'本机传播解码，含提示初始化':'仅脉冲传播';
  $('rate').textContent=rate==null?'—':(rate>=10000?(rate/1e4).toFixed(1)+' 万':format(Math.round(rate)))+' 点/秒';
  $('trace').textContent='同拍 '+format(data.same)+' · 跨拍 '+format(data.cross)+' · 触达 '+format(data.touched);
  $('trace').title='本次脉冲事件 '+format(data.events);
  Spine28.preview(data.synapse);
  return
 }
 $('pulseMs').title='';
 const dt=data.propagateMs,rate=dt>0?(data.ids.length-1)*1000/dt:null;
 $('pulseMs').textContent=ms10(dt);
 $('rate').textContent=rate==null?'—':(rate>=10000?(rate/1e4).toFixed(1)+' 万':format(Math.round(rate)))+' 点/秒';
 $('trace').textContent=data.events?'同拍 '+format(data.events.same)+' · 跨拍 '+format(data.events.cross)+' · 只收 '+format(data.events.terminal||0)+' · 停止 '+format(data.events.stop):'';
 if(data.events)$('shActual').textContent='三阶方向核 · 基础衰减 ρ = '+data.events.decay.toFixed(3);
 drawFan(data);
 if(labels){
  const counts=new Uint32Array(256);
  for(const i of data.ids)counts[labels[i]]++;
  const k=counts.indexOf(Math.max(...counts));
  $('className').textContent=classes[k].zh;$('evidence').textContent='本地 PLY · 选区占比 '+(100*counts[k]/data.ids.length).toFixed(1)+'%';
  semanticClass=k;paint();queue();ready()
  }else if(knownCloud()){
  recognize18(data)
 }
}
// Attach a classifier only to a completed selection. No calls from model loading or mapping.
const cachedHeads18=new Map();
let sequence18=0,pending18=false,frameStamp18='',flight18=null,queuedTime18=null;
const prepared18=new Map();
function prepare18(key,bytes){
 const epoch18=epoch;
 if(!$('name18').checked||!Heads18[key])return;
 head18(Heads18[key],bytes).then(()=>{
    if(epoch===epoch18)$('semBox').dataset.weights='ready'
 }).catch(()=>{if(epoch===epoch18)$('semBox').dataset.weights='retry'})
}
function provenance18(){
 return ownRadio()?'同源 · RADIO → SigLIP2-g':'语言头 · 训练时由 RADIO 对齐'
}
function ready18(){
 $('classOpt18').hidden=!knownCloud()||!!labels;$('budget18').hidden=true;
 if(!knownCloud()||labels)return;
 const on=$('name18').checked;
 $('projectionName').textContent=on?'点击后识别 · 32 维 → MLP → 159 类':'仅实例 · 不运行语言头';
 $('className').textContent=on?'点选识别类别':'点选三维实例';
 $('evidence').textContent=on?provenance18():'保留本模型的三维特征和传播结果';
 $('read18').hidden=true;$('read18').open=false;
}
async function head18(m,raw){
 if(cachedHeads18.has(m.sha))return cachedHeads18.get(m.sha);
 const task=(async()=>{
   const [h,w]=await Promise.all([raw?.byteLength?raw:W10read(m,'','high'),words11()]);
   if(w.error)throw Error(w.error);
   const sig=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',h)),x=>x.toString(16).padStart(2,'0')).join('');
   if(sig!==m.weights)throw Error('分类头校验未通过');
   const net=GSNClassifier18.bind(h,w,m.n);prepared18.set(m.sha,net);return net
 })();
 cachedHeads18.set(m.sha,task);
 try{return await task}catch(e){cachedHeads18.delete(m.sha);throw e}
}
function sample18(data){
 const mean=Array.from(data.pooled.mean),pack=activePack();
 return {time:new Date().toISOString(),scene:scene(),teacher:teacher(),view:view(),seed:data.seed,click:selected,
   count:data.ids.length,observed:data.pooled.seen,category:null,space:'GSN/own/3D/32',feature:mean,sourceFeature:mean,cloudKind,
   sourceFeatureSha:pack.featureSha,plySha:pack.plySha,headSha:null,gate:'self12',events:data.events,
   synapseSha:BOOT.packs[scene()+'-'+teacher()+'-syn'].sha,backbone:pack.backbone,
   direction:gate11.direction,gateThreshold:data.seedThreshold,gateLow:data.twoThreshold,keyMs:data.anchorMs,
   steps:data.waves.length-1,instanceMs:data.ms,propagateMs:data.propagateMs,poolingMs:data.pooled.ms,semanticMs:null,
   classifier:'disabled',release:18}
}
async function recognize18(data){
 const serial=++sequence18,stamp=epoch,key=scene()+'-'+teacher();
 const live=()=>stamp===epoch&&serial===sequence18&&key===scene()+'-'+teacher()&&data===result&&!busy;
 const row=sample18(data);
 if(!$('name18').checked){
    delete data.live18;delete data.clock18;
    $('className').textContent='已选中 '+format(data.ids.length)+' 个高斯';
    $('semMs').textContent='聚合 '+ms10(data.pooled.ms);
    $('evidence').textContent='仅保留 '+format(data.pooled.seen)+' 个有效高斯的池化向量';
    remember17(row);return
 }
 pending18=true;$('save').disabled=true;$('className').textContent='实时识别中';
 const m=Heads18[key],started=performance.now();
 try{
   if(!m||m.model!==teacher()||m.source!==row.sourceFeatureSha||m.field!==activePack().sha||m.n!==model.xyz.length/3)
       throw Error('当前点云与分类头不匹配');
   const clock=data.clock18;delete data.clock18;
   const early=data.live18;delete data.live18;
   const net=prepared18.get(m.sha)||await head18(m,mlpBytes);
   if(!live())return;
   const inputReady=performance.now();
   const hit=early||net.forward(data.pooled);
   const finished=performance.now();
   const total=clock?(clock.finished??finished)-clock.shot:null;
   const entire=early?hit.ms:finished-started+data.pooled.ms;
   if(clock){
     Object.assign(row,{pickMs:clock.pick,workerReturnMs:clock.arrived-clock.send,rayToSelectionMs:clock.arrived-clock.shot,rayToClassMs:total});
     $('budgetTime18').textContent=ms10(total);
     $('budgetTime18').style.color=total>100?'#ffba7d':'var(--mint)';
     $('budget18').hidden=false
   }
   const top=hit.top.map(x=>({...x,name:classes[x.key].zh,english:classes[x.key].en}));
   semanticClass=top[0].key;
   $('semMs').textContent='语义 '+ms10(hit.ms);
   $('semMs').title='含池化和权重加载 '+ms10(entire);
   $('className').textContent='预测 · '+top[0].name;
   $('ranking').textContent=top.slice(0,3).map(x=>x.name+' '+x.cos.toFixed(3)).join('  /  ');
   $('ranking').title='余弦分数，非置信概率';
   $('evidence').textContent=provenance18()+' · 分差 '+hit.gap.toFixed(4);
   $('read18').hidden=false;
   $('stage18').textContent=(clock?'射线拾取 '+ms10(clock.pick)+'，发出任务到收到三维选区 '+ms10(row.workerReturnMs)+'。':'')+'选区 '+format(hit.seen)+' 个有效高斯 → 32 维池化 '+ms10(data.pooled.ms)+' → 128 维 ReLU 和跳连 → 1536 维向量 '+ms10(hit.mlpMs)+' → 159 类得分 '+ms10(hit.linearMs)+'。权重就绪 '+ms10(inputReady-started)+'，语义合计 '+ms10(entire)+'。'+(clock?'总时间从射线请求到类别可用，含实例解码和线程传输，不含首次模型载入及后续绘制。目标约 100 ms。':'');
   Object.assign(row,{feature:Array.from(hit.feature),space:'GSN12/3D/MLP/SigLIP2-g/1536',classId:semanticClass,
     classifier:ownRadio()?'native-radio-mlp':'radio-aligned-mlp',forward:hit.call,category:top[0].english,categoryZh:top[0].name,
     cosine:top,margin:hit.gap,scores:Array.from(hit.scores),headSha:m.weights,vocabulary:BOOT.latent.vocabulary.sha,
     mlpMs:hit.mlpMs,linearMs:hit.linearMs,semanticMs:hit.ms,headReadyMs:inputReady-started,
     semanticWithLoadMs:entire});
   remember17(row);paint();queue();ready()
 }catch(e){
   if(!live())return;
   semanticClass=0;$('className').textContent='类别未确定';$('evidence').textContent=e.message;
   $('ranking').textContent='';$('read18').hidden=true;
   remember17({...row,classifier:'failed',error:e.message})
 }finally{
   if(live()){pending18=false;enable()}
 }
}
$('name18').onchange=()=>{
 if(!knownCloud()||labels)return;
 ++sequence18;pending18=false;semanticClass=0;
 $('ranking').textContent='';$('semMs').textContent='—';ready18();enable();
 if(loaded&&!busy&&result){paint();queue();ready();recognize18(result)}
};
function remember17(row){
  records.push(row);records=records.slice(-100);
  let saved=true;
  try{
   const n=Number(localStorage.getItem(logKey+'.total'))||0;
   localStorage.setItem(logKey+'.'+(n%100),JSON.stringify(row));
   localStorage.setItem(logKey+'.total',String(n+1))
  }catch{saved=false}
  $('exportFeature').lastElementChild.textContent='导出记录 · '+records.length+(saved?'':'（仅本次）');
  $('exportFeature').hidden=false;
}
function preview10(raw){
 const n=new Uint32Array(raw,0,1)[0],range=new Float32Array(raw,4,6),originalIds=new Uint32Array(raw,28,n);
 const pts=new Uint16Array(raw,28+4*n,3*n),s=new Uint16Array(raw,28+10*n,n),rgb=new Uint8Array(raw,28+12*n,3*n);
 const xyz=new Float32Array(n*3),tangent=new Float32Array(n*6),opacity=new Uint8Array(n).fill(250);
 for(let i=0;i<n;i++){
  for(let j=0;j<3;j++)xyz[i*3+j]=range[j]+range[3+j]*pts[3*i+j];
  const e=s[i]>>10,v=s[i]&1023;
  tangent[6*i]=e?(1+v/1024)*2**(e-15):v*2**-24
 }
 return {xyz,originalIds,tangent,opacity,rgb,iso:true,preview:true}
}
$('isolate').onclick=()=>{
 if(!count())return;
 isolated=!isolated;pose();enable()
};
$('allCloud').onclick=()=>{
 if(isolated){isolated=false;pose()}
 clear();$('example').value='custom';ready()
};
function methods(initial=false){
 if(use28){
  $('method').replaceChildren(new Option($('decoder28').selectedOptions[0].text,'scale'));
  $('description').textContent=choices.scale[1]+(variant28()==='Reach'?'远程突触沿每个核方向，在学习的特征尺度附近寻找物理地址，已有连接不重复计入。':'');
  return
 }
 $('method').replaceChildren(new Option(choices.confirm[0],'confirm'));
 $('description').textContent=choices.confirm[1]
}
// At most one additional scene on a desktop. Keep the exact scene-specific
// graph in its own worker, and discard it after an idle minute.
let dormant12,workerScene12,resumed12;
function changeScene(first=false){
 previous14=prime14=pending14=null;
 exitLocal();
 const sc=scene();
 const next=!matchingFile&&dormant12?.scene===sc&&dormant12.worker.scale28===wants28()?dormant12.worker:null;
 if(next){clearTimeout(dormant12.timer);dormant12=null}
 if(worker&&loaded&&!busy&&workerScene12&&cloudKind==='rvq'&&navigator.deviceMemory>=8&&!online){
  if(dormant12){clearTimeout(dormant12.timer);dormant12.worker.terminate()}
  worker.onmessage=worker.onerror=null;
  worker.postMessage({type:'park'});
  dormant12={worker,scene:workerScene12,timer:setTimeout(()=>{dormant12?.worker.terminate();dormant12=null},60000)}
 }else worker?.terminate();
 worker=null;resumed12=next;
 model=photo=vertices=frame=picks=idbuf=order=labels=latent=queued=null;
 pixels=null;isolated=false;loaded=busy=false;
 $('empty').hidden=false;$('empty').textContent='正在加载三维场景';semanticClass=0;
 $('view').replaceChildren(...catalog[sc].map(c=>new Option('相机 '+c.view,c.view)));
 const custom=new Option('自由点选','custom');
 $('example').replaceChildren(custom,...examples[sc].map(z=>new Option(z.name,z.idx)));
 const hint=first&&sc===params.get('scene'),v=Number(params.get('view')),x=Number(params.get('x')),y=Number(params.get('y'));
 const vc=hint&&catalog[sc].find(c=>c.view===v);
 const preset=hint&&params.has('idx')&&examples[sc].find(o=>o.idx===Number(params.get('idx')));
 let query;
 if(vc&&params.has('x')&&params.has('y')&&Number.isInteger(x)&&Number.isInteger(y)&&x>=0&&x<vc.size[0]&&y>=0&&y<vc.size[1])query={view:v,x,y};
 else if(preset){query={view:preset.src,x:preset.x,y:preset.y};$('example').value=String(preset.idx)}
 $('view').value=String(query?.view??vc?.view??examples[sc][0].src);
 switchView();bind(true,query)
}
function modelInfo(sc,t){
 const desc=BOOT.packs[sc+'-'+t],key=desc.plySha||desc.sha;
 $('modelName').textContent=sc+'/'+t+'.ply';$('modelName').title=activePack().backbone;
 $('finger').textContent='32 维 · '+(desc.plySha?'源文件 ':'数据包 ')+key.slice(0,10);
 $('finger').title='SHA-256 '+key;
 if(use28){
  $('modelName').textContent='SAM 2.1 · Hiera L';
  $('finger').textContent='原始 256 维 · 冻结特征';
  $('finger').title='浏览器几何 SHA-256 '+desc.geometrySha;
  return
 }
 
 $('shActual').textContent='三阶方向核参与传播 · 曲面为出边投影';
 $('policyDetail').textContent='每个高斯沿 12 个近邻、补充的反向边与组内远端边传播。三阶球谐核按方向调制局部输入。当前输入不足时，神经元可利用逐拍衰减的记忆。即使输入饱和也无法越过阈值时，停止接收。';
}
const wants28=()=>teacher()==='sam2'&&!!variant28()&&!matchingFile;
function bind(first,query){
 use28=wants28();
 if(worker&&worker.scale28!==use28){worker.terminate();worker=null;previous14=pending14=null;first=true}
 if(use28&&worker&&workerScene12!==scene())first=true;
 if(use28&&query?.seed!=null&&!query.screen)query=null;
 prompts28.start();
 flight18=null;
 reset12();worker12();
 const sc=scene(),t=teacher(),stamp=++epoch;
 loaded=busy=false;labels=picks=null;queued=query;modelInfo(sc,t);
 if(isolated){isolated=false;pose()}
 clear();methods();
 status(first?'正在读取场景':'正在更换模型','wait');
 latent=null;mlpBytes=null;gate11=null;
 if(first&&BOOT.preview[sc]&&!model)W10read(BOOT.preview[sc],'','high').then(raw=>{
  if(stamp!==epoch||model)return;
  model=preview10(raw);setCamera();plot();performance.mark('gsn-preview');
  status('三维预览 · 可旋转或点选','wait')
 }).catch(e=>console.warn(e.message));
 try{
  if(first){worker?.terminate();worker=resumed12||new Worker(use28?'geometry28.js':'worker18.js');worker.scale28=use28;if(resumed12)first=false;resumed12=null;workerScene12=sc}
  const current=worker;
  const reusable=previous14?.model.teacher===t?previous14:null;
  current.onerror=e=>{if(stamp===epoch)fail(e.message||'无法启动解码线程')};
  current.onmessage=({data})=>{
   if(stamp!==epoch||worker!==current)return;
   try{
    // Rapid teacher changes coalesce behind an in-flight load. Discard
    // every message belonging to an abandoned owner, including its cloud.
    if(pending14?.worker===current){
     if(pending14.next){
      if(data.type==='error'){pending14=null;bind(true,queued);return}
      if(data.type==='loaded'){
       const request=pending14.next;pending14.next=null;
       current.postMessage(request)
      }
      return
     }
     if(data.type==='loaded'||data.type==='error')pending14=null
    }
    if(data.type==='error')throw Error(data.message);
    if(data.type==='progress'){
     const phase=queued?'已记录点选':model?.preview?'三维预览':'正在载入';
     status(phase+' · '+(data.done/1e6).toFixed(1)+' / '+(data.total/1e6).toFixed(1)+' MB','wait')
    }
    if(data.type==='cloud'){
     const keep=!!model&&(!model.preview||zoom!==1||yaw||pitch||panX||panY);
     if(data.teacher!==t||data.reuse14&&reusable?.model.owner14!==data.owner14)throw Error('模型缓存不匹配');
     // On desktops keep at most one previous camera transform (under 48 MiB).
     // Cache neither selections nor semantic results. Low-memory devices skip it.
     previous14=model?.owner14&&model.xyz.length/3*100<=48*1048576&&navigator.deviceMemory>=8?
      {model,initial:{view:view(),vertices,axes}}:null;
     const initial=data.reuse14?reusable.initial:data.initial14,render=data.render14;
     data.initial14=data.render14=null;
     model=data.reuse14?reusable.model:data;order=new Uint32Array(model.xyz.length/3);idbuf=null;setCamera(keep,initial,render);plot()
    }
    if(data.type==='loaded'){
     if(!model||model.preview||data.n!==model.xyz.length/3||data.teacher!==t)throw Error('场景和模型不匹配');
     mlpBytes=data.head;gate11=data.policy;
     cloud.dataset.loading=JSON.stringify({...data.timing,hit:data.cached,engine:data.engine});
     if(!use28){
      if(!mlpBytes||mlpBytes.byteLength!==(t==='radio'?264836:0)||!gate11)throw Error('点云与三维读出不匹配');
      $('shActual').textContent='三阶方向核 · 基础衰减 ρ = '+gate11.rho.toFixed(3)
     }
     latent=null;
     picks=data.picks;engine=data.engine||'js';loaded=true;
     if(use28)$('semBox').dataset.weights='off';
     else{$('semBox').dataset.weights='loading';prepare18(sc+'-'+t,mlpBytes)}
     enable();ready();paint();queue();
     performance.mark('gsn-ready');
     
     const request=queued;queued=null;
     if(request?.screen){
       const q=request.screen;
       if(view()!==q.view){$('view').value=String(q.view);switchView()}
       frame={...q.frame};pitch=q.pitch;yaw=q.yaw;zoom=q.zoom;panX=q.panX;panY=q.panY;
       $('home').textContent=Number(zoom.toFixed(2))+'×';
       point12={u:q.u,v:q.v,pose:viewKey12(),shot:performance.now(),repick:true};
       status('按新模型重新拾取','wait');plot()
     }else if(request)decode(request)
    }
    if(data.type==='features'&&data.teacher===teacher()){
     try{
      const blob=modelBlob11(model,data.features,sc,t,BOOT.packs[sc+'-'+t],mlpBytes);
      download(blob,'ply',sc+'-'+t+'-web.ply');
     }catch(e){status('模型导出失败 · '+e.message)}
     finally{$('exportModel').disabled=false}
    }
    if(data.type==='result')answer(data)
   }catch(e){fail(e)}
  };
  const owned=matchingFile?.key===sc+'-'+t?matchingFile:null;
  cloudKind=owned?.kind||'rvq';matchingFile=null;
  const request={type:first?'load':'teacher',scene:sc,teacher:t,manifest:BOOT.packs,cameras:catalog[sc],file:owned?.file,view14:view(),display14:owned?null:reusable?.model.owner14};
  if(pending14?.worker===current)pending14.next=request;
  else{pending14={worker:current};current.postMessage(request)}
 }catch(e){fail(e)}
}
$('scene').onchange=()=>changeScene();
$('teacher').onchange=()=>bind(!worker||workerScene12!==scene()||!loaded&&pending14?.worker!==worker,queued||(point12?.repick?{screen:{u:point12.u,v:point12.v,view:view(),frame:{...frame},pitch,yaw,zoom,panX,panY}}:selected));
$('decoder28').onchange=()=>{
 if(!use28||!wants28()||!worker||workerScene12!==scene()){$('teacher').onchange();return}
 // Do not re-pick or reload geometry across V28 modes. Keep the camera and
 // restore the original positive/negative edits, never the old membership.
 busy=false;isolated=false;clear(true);methods();
 if(loaded)ready();
 prompts28.switchVariant()
};
$('view').onchange=switchView;$('example').onchange=()=>{
 if($('example').value==='custom')$('allCloud').click();
 else replay()
};
$('method').onchange=$('multiHit').onchange=()=>decode(selected);
$('retry').onclick=()=>{if(scene()==='local'){$('localFile').click();return}if(catalog[scene()])changeScene();else location.reload()};
$('exportModel').onclick=()=>{
 if(!loaded||busy||use28||scene()==='local')return;
 $('exportModel').disabled=true;
 worker.postMessage({type:'features',teacher:teacher()})
};
function download(blob,ext,name){
 if(!blob)return;
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);
 a.download=name||[scene(),teacher(),use28?'V28-'+variant28():semantic()?'class'+semanticClass:method(),result?.seed??'all','wave'+$('wave').value,'view'+view()].join('-')+'.'+ext;
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000)
}
$('save').onclick=()=>{
 if(pending18||busy||!result)return;
 stop();if(result&&Number($('wave').value)!==lastWave())show(lastWave());
 const {xyz,rgb,originalIds}=model,sem=semantic(),stride=sem?23:19;
 const n=count();
 const used=sem?[semanticClass]:[];
 const names=used.map(k=>'comment class '+k+' '+classes[k].en.replace(/[^\x20-\x7e]/g,' '));
 if(use28)names.push('comment V28 SAM2.1 '+variant28()+' prompts '+prompts28.points().map(p=>(p.label?'+':'-')+p.id).join(' '));
 const header=['ply','format binary_little_endian 1.0','comment GSN '+scene()+' '+teacher()+' '+(sem?'selected class':'pulse instance'),...names,...(sem&&knownCloud()&&!labels?['comment GSN18 realtime MLP '+Heads18[scene()+'-'+teacher()].weights]:[]),'element vertex '+n,'property float x','property float y','property float z','property uchar red','property uchar green','property uchar blue','property uint gaussian_id',...(sem?['property uchar semantic_class','property uchar original_red','property uchar original_green','property uchar original_blue']:[]),'end_header',''].join('\n');
 const out=new DataView(new ArrayBuffer(stride*n));
 for(let i=0;i<n;i++){
  const id=result.ids[i],c=sem?colors[semanticClass]:0;
  for(let k=0;k<3;k++){
   out.setFloat32(stride*i+4*k,xyz[3*id+k],true);
   out.setUint8(stride*i+12+k,sem?c>>(16-8*k)&255:rgb[3*id+k]);
   if(sem)out.setUint8(stride*i+20+k,rgb[3*id+k])
  }
  out.setUint32(stride*i+15,originalIds?.[id]??id,true);
  if(sem)out.setUint8(stride*i+19,semanticClass)
 }
 download(new Blob([header,out.buffer],{type:'application/octet-stream'}),'ply')
};
$('snapshot').onclick=()=>{
 stop();if(result&&Number($('wave').value)!==lastWave())show(lastWave());paint();clearTimeout(settleTimer);orbiting=false;
 shot12=viewKey12();plot()
};
function capture12(){
 if(scene()==='local'){cloud.toBlob(blob=>download(blob,'png'),'image/png');return}
 const target=document.createElement('canvas');target.width=1920;target.height=1020;
 const g=target.getContext('2d'),mint='#64ecc5',sub='#aed3d4';
 function text(s,x,y,size,c='#eef8fb'){
  g.fillStyle=c;g.font='550 '+size+'px system-ui,"Noto Sans CJK SC",sans-serif';g.fillText(s,x,y)
 }
 function tile(c,left){
  const z=Math.min(894/c.width,650/c.height);
  g.fillStyle='#192f39';g.fillRect(left,157,894,650);
  g.drawImage(c,left+(894-c.width*z)/2,157+(650-c.height*z)/2,c.width*z,c.height*z)
 }
 g.fillStyle='#0b2026';g.fillRect(0,0,1920,1020);
 text((use28?'GSN  V28':'GSN  W14')+'     /     '+scene()+'     /     '+$('teacher').selectedOptions[0].text,48,64,35,mint);
 text(semantic()?'选区类别 · '+classes[semanticClass].zh:$('method').selectedOptions[0].text,978,64,28);
 text('参考相机 '+view()+'　·　'+($('overlay').checked?'叠加选区':'原图'),48,129,24,sub);
 text('三维视角　·　'+$('wave-count').textContent+'　·　'+format(count())+' 个高斯',978,129,24,sub);
 tile(pic,48);tile(cloud,978);
 text('实例解码 '+$('ms').textContent+'　　'+$('seed').textContent,48,889,33);
 text('传播 '+$('pulseMs').textContent+'　·　'+$('rate').textContent+'　·　'+(knownCloud()?$('semMs').textContent+'　·　':'')+'SH '+(shOn?3:0)+'　/　耗时不含资源载入与绘制',48,953,23,sub);
 target.toBlob(blob=>download(blob,'png'),'image/png')
}
// Local-mode state exists only while the user's PLY is open. No server-side upload.
const localMode={
 pulse:['同拍 B/W','读取文件中的突触权值和偏置，同一拍的输入累加后决定激活。'],
 feature:['冻结特征','沿空间邻域按特征余弦相似度生长，不使用内置场景的权重。'],
 colour:['颜色邻域','文件未包含突触和特征，使用颜色与空间邻近关系选取连通点。'],
 space:['空间连通','文件只有坐标，按点间距选取空间连通点。']
};
Object.assign(choices,localMode);
let online,loadingFile;

function exitLocal(){
 if(!online)return;
 const sc=scene();
 $('teacher').replaceChildren(...online.teachers);
 $('teacher').value=online.teacher;
 $('scene').querySelector('[value="local"]')?.remove();
 $('scene').value=sc;
 classes=online.classes;colors=online.colors;
 document.body.classList.remove('local');
 online=null
}
function useLocal(file,data,thread){
 reset12();
 const {mode,cam,groups}=data;
 if(!online)online={teachers:[...$('teacher').options],teacher:teacher(),classes,colors};
 document.body.classList.add('local');
 $('scene').querySelector('[value="local"]')?.remove();
 $('scene').add(new Option(file.name,'local'));$('scene').value='local';
 $('teacher').replaceChildren(new Option(choices[mode][0],mode));
 use28=false;prompts28.start();
 $('method').replaceChildren(new Option(choices[mode][0],mode));
 $('description').textContent=choices[mode][1];
 $('view').replaceChildren(new Option('本地',1));
 catalog.local=[cam];
 $('localName').textContent=file.name;
 $('localInfo').textContent=[format(data.model.xyz.length/3)+' 个高斯点',data.dim?data.dim+' 维特征':'',groups?groups.length+' 个类别':''].filter(Boolean).join(' · ');
 $('localDesc').textContent=choices[mode][1];

 previous14=prime14=pending14=null;
 worker?.terminate();worker=thread;workerScene12=null;
 worker.onmessage=({data})=>{
  if(worker!==thread)return;
  if(data.type==='error'){busy=false;enable();status(data.message);return}
  if(data.type==='result')answer(data)
 };
 worker.onerror=e=>{if(worker===thread)fail(e.message||'本地文件解码失败')};
 ++epoch;++photoVersion;stop();
 model=data.model;order=new Uint32Array(model.xyz.length/3);
 photo=picks=latent=queued=selected=idbuf=pixels=null;
 semanticClass=0;labels=data.labels||null;sequence18++;pending18=false;$('budget18').hidden=true;$('classOpt18').hidden=true;$('read18').hidden=true;

 if(groups){
  classes={0:online.classes[0]};colors=new Uint32Array(256);
  for(const [i,name,raw]of groups){
   const match=name&&online.classes[raw]?.en===name?online.classes[raw]:null;
   const color=online.classes[1+(i-1)%159].color;
   classes[i]=match||{zh:name||'类别 '+raw,en:name||'class '+raw,color};
   colors[i]=parseInt(classes[i].color.slice(1),16)
  }
 }
 busy=false;loaded=true;isolated=false;
 clear();setCamera();plot();ready();enable()
}
function importPLY(file){
 if(!file||loadingFile||busy||!colors)return;
 if(!file.name.toLowerCase().endsWith('.ply')){status('请拖入 PLY 文件');return}
 const thread=new Worker('local9.js');loadingFile=thread;
 const finish=()=>{
  clearTimeout(timer);loadingFile=null;$('scene').disabled=false;$('import').disabled=false;
  document.querySelector('main').inert=false;enable()
 };
 const cancel=e=>{
  if(loadingFile!==thread)return;
  thread.terminate();finish();status('无法读取 PLY · '+e)
 };
 const timer=setTimeout(()=>cancel('文件解码超时'),45000);
 thread.onerror=e=>cancel(e.message||'格式不支持');
 thread.onmessage=({data})=>{
  if(loadingFile!==thread)return;
  if(data.type==='error'){cancel(data.message);return}
  if(data.type==='known'){
   const entry=BOOT.packs[data.scene+'-'+data.teacher];
   if(!entry||![entry.plySha,entry.webSha].includes(data.sha)){cancel('源模型校验失败');return}
   thread.terminate();finish();exitLocal();
   matchingFile={key:data.scene+'-'+data.teacher,kind:data.sha===entry.plySha?'native':'web',file};
   if(data.teacher==='sam2')$('decoder28').value='w14';
   $('scene').value=data.scene;$('teacher').value=data.teacher;changeScene();
   $('finger').textContent=data.sha===entry.plySha?'已匹配 · 原文件全精度传播':'已匹配 · 网页 PLY 与 MLP';return
  }
  try{useLocal(file,data,thread);finish()}catch(e){cancel(e.message)}
 };
 $('scene').disabled=$('teacher').disabled=$('import').disabled=true;
 document.querySelector('main').inert=true;
 status('正在本机读取 PLY','wait');
 const known=[];
 for(const [tag,m]of Object.entries(BOOT.packs))if(m.plySha&&(file.size===m.n*440+2893||file.size===m.webBytes)){
  const [scene,teacher]=tag.split('-');known.push({scene,teacher,sha:file.size===m.webBytes?m.webSha:m.plySha})
 }
 thread.postMessage({type:'open',file,known})
}
$('import').onclick=()=>$('localFile').click();
$('localFile').onchange=e=>{importPLY(e.target.files[0]);e.target.value=''};
window.addEventListener('dragover',e=>{
 if(!e.dataTransfer.types.includes('Files'))return;
 e.preventDefault();e.dataTransfer.dropEffect='copy';document.body.classList.add('drag')
});
window.addEventListener('dragleave',e=>{if(!e.relatedTarget)document.body.classList.remove('drag')});
window.addEventListener('drop',e=>{
 e.preventDefault();document.body.classList.remove('drag');importPLY(e.dataTransfer.files[0])
});

const prompts28=initPrompts28({$,scene,variant:variant28,active:()=>use28,modelReady:()=>loaded,save:download,ms:ms10,
 empty(){
  if(!use28)return;
  busy=false;point12=queued=null;
  if(isolated){isolated=false;pose()}
  clear();$('example').value='custom';if(loaded)ready()
 },
 setWaiting(){
  stop();busy=true;enable();status('V28 · 正在传播','wait')
 },
 onDone(data,point,shot){
  stop();busy=false;selected=point;clickAt=shot;
  const a=prompts28.points(),p=a.filter(r=>r.label).length;
  $('seed').textContent=(a.length===1?'种子':'正点 '+p+' · 负点 '+(a.length-p)+' · 末个正点')+' #'+data.seed;
  setResult(data);describe(data);
  if(isolated)pose();
  requestAnimationFrame(()=>{if(data===result&&!busy){
   $('trace').dataset.display=String(performance.now()-shot);
   $('trace').title+=' · 点击至送绘 '+ms10(performance.now()-shot)
  }});
  pulse14(data)
 },
 onError(message,keepWaiting=false){
  if(!keepWaiting)busy=false;
  enable();paint();queue();status(message,'notice')
 }
});
(async()=>{
 enable();
 ({catalog,examples,classes}=BOOT);
 colors=new Uint32Array(256);
 for(const [k,c]of Object.entries(classes))colors[k]=parseInt(c.color.slice(1),16);
 const names=Object.keys(catalog);
 $('scene').replaceChildren(...names.map(sc=>new Option(sc,sc)));
 $('scene').value=names.includes(params.get('scene'))?params.get('scene'):'scan97';
 $('scene').disabled=false;$('import').disabled=false;
 if([...$('teacher').options].some(c=>c.value===params.get('teacher')))$('teacher').value=params.get('teacher');else $('teacher').value='sam2';
 $('multiHit').checked=params.get('pick')==='ray';
 const decoder=(params.get('decoder')||params.get('mode')||'').toLowerCase();
 $('decoder28').value=['scale','v28'].includes(decoder)?'v28':['linear','reach','w14'].includes(decoder)?decoder:'context';
 changeScene(true)
})().catch(fail);
initSurface14({$,scene,teacher,cloud,clamp,status,current:()=>({model,result,idbuf})})
})();
