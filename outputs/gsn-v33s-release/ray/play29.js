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
const variant28=()=>Plans30.now().id;
const knownCloud=()=>!!BOOT.packs[scene()+'-'+teacher()];
const version29=()=>Plans30.now().name;
const level33=h=>h?(h.requested==='auto'?'自动 → ':h.requested==='score'?'V33S → ':'手动 · ')+(h.selected==='whole'?'整体':h.selected==='middle'?'中层':'部件'):'';
const named29={archive:true,external:true};
let waiting29=null,ticket29=0,namer29=null,carry29=null;
const extra29=()=>GSN29.packs[scene()]||null;
const prefix29=p=>p.group==='Tanks & Temples'?'TT':p.group==='Mip-NeRF 360'?'NeRF':'DTU';
// Preserve the supervised defaults. Following a ray decoder is an explicit
// per-tab choice, cleared by a different selection or local file import.
let remembered29,extChoice30='v30stable',follow31='';
const retained31=k=>k==='v33'||k==='v32c'||k==='v32b'||k==='v32'||k==='v31'||k==='v31r'||k==='v31c'?k:'';
function scope29(){
 const extra=extra29(),box=$('decoder28');
 if(matchingFile)follow31='';
 if(extra){
  if(!remembered29){remembered29={teacher:teacher(),mode:follow31?'w14':box.value};box.value=extChoice30}
  $('teacher').value='sam2'
 }else if(remembered29){
  if(!matchingFile){$('teacher').value=remembered29.teacher;box.value=remembered29.mode}
  remembered29=null
 }
 if(follow31){$('teacher').value='sam2';box.value=follow31}
 for(const opt of box.options)opt.hidden=opt.disabled=!extra&&!!Plans30.get(opt.value).graph;
 if(!extra&&Plans30.get(box.value).graph)box.value='w14';
 box.querySelector('[value=w14]').textContent=extra?'W14 · 标准复刻':'W14 · 定版';
 box.disabled=false;
 $('teacher').title=box.title=extra?'扩展场景使用独立的 SAM2 高斯。切换方案会在同一重建上重新传播。':'';
 $('radioHelp').hidden=!!extra;
 $('coreExportHelp29').hidden=!!extra;
 $('exportModel').hidden=!!extra;
 $('helpExtra29').hidden=!extra;
 $('storageNote12').textContent=extra?'按需缓存三维重建和本场 W14 权重。参考照片在切换相机时读取。':'可预先缓存高斯渲染包。参考照片在切换相机时读取。';
}
// The optional namer can see finalized IDs and the archived SAM2 field.
// No result of this promise is returned to the segmentation code.
function stopNamer29(){
 if(!namer29)return;
 const w=namer29;namer29=null;
 w.terminate();w.reject?.(Error('已取消独立命名'))
}
function poolSelection29(ids){
 const field=activePack(),g=BOOT.packs[scene()+'-gs'];
 if(extra29()||!use28||!$('name18').checked||teacher()!=='sam2'||!field||!g||model.xyz.length!==3*field.n)
   throw Error('仅可对相同点序的内置 SAM2 场景进行选后命名');
 const w=namer29??=new Worker('names29.js'),ticket=++ticket29;
 w.reject?.(Error('点选已更改'));
 const owner=field.sha+'@'+g.sha;
 return new Promise((resolve,reject)=>{
   w.reject=reject;
   w.onmessage=({data:r})=>{
    if(r.ticket!==ticket)return;
    w.reject=null;
    if(r.error||r.owner!==owner||r.pooled?.mean?.length!==32)reject(Error(r.error||'独立命名数据不匹配'));
    else resolve(r)
   };
   w.onerror=e=>{e.preventDefault();w.reject=null;reject(Error(e.message||'命名线程启动失败'));stopNamer29()};
   w.postMessage({ticket,field,order:g,ids})
 })
}
function dispatch29(prompts,signal){
 return new Promise((resolve,reject)=>{
  const ticket=++ticket29;
  waiting29={ticket,resolve,reject};
  signal.addEventListener('abort',()=>{
   if(waiting29?.ticket===ticket)waiting29=null;
   reject(new DOMException('已取消点选','AbortError'))
  },{once:true});
  worker.postMessage({type:'click',ticket,prompts,teacher:teacher()})
 })
}
choices.scale=['无掩码训练','在冻结的 SAM2 编码器特征上联合学习突触权重和偏置。'];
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
// Supplementary camera records contain calibration only. The original
// camera list sent to each legacy worker is immutable.
const additional31=(s,v)=>Views31[s]?.find(c=>c.view===v);
const lookup31=(s,v)=>catalog[s]?.find(c=>c.view===v)||additional31(s,v);
const virtual31=()=>!!additional31(scene(),view());
const camera=()=>additional31(scene(),view())||opticalCamera29(lookup31(scene(),view()),display29);
let sensorRequest31;
function cameraMenu31(sc,requested=false){
 const box=$('view'),active=box.value,group=box.querySelector('optgroup[data-views31]');
 const extra=Views31[sc];
 const visible=!!extra?.length&&(requested||Plans30.usesRay()||virtual31());
 if(!visible){group?.remove();return}
 if(group)return;
 const g=document.createElement('optgroup');g.label='补充机位 · 三维渲染';g.dataset.views31='1';
 g.append(...extra.map(c=>new Option('标定 '+c.view,c.view)));box.append(g);
 if(active)box.value=active
}
function title31(){
 const virtual=virtual31(),label=$('cameraTitle32');
 if(virtual){
  label.textContent='标定渲染';label.title='按所选相机的原始内外参，从当前三维高斯现场渲染。此处没有相机照片。'
 }else if(!display29?.intrinsic32){label.textContent='参考相机';label.title=''}
 pic.setAttribute('aria-label',virtual?'点选标定机位的三维渲染':'点选参考照片')
}
let display29=null;
const dense32=()=>Plans30.surface(scene())||null;
// Fixed physical viewport. Only the camera moves when adjusting the 3D distance.
function canvasZoom32(){
 const box=$('cloud-box'),home=$('home');
 box.style.removeProperty('transform');
 box.dataset.scaled='false';
 home.textContent=Number(zoom.toFixed(2))+'×';
 home.title='恢复初始相机距离和画面中心';
 home.setAttribute('aria-label',home.title)
}
const tier32=()=>extra29()?'dense':'base';
const viewResult32=()=>result;
const direct35=()=>!!extra29()&&!use28;
function index32(){
 const ids=viewResult32()?.ids;
 if(!model?.xyz)return;
 const n=model.xyz.length/3;
 if(order?.length!==n)order=new Uint32Array(n);else order.fill(0);
 if(ids)for(let i=0;i<ids.length;i++)order[ids[i]]=i+1
}
function stats32(){
 const m=display29;
 $('parents32').hidden=!m?.w14Mode;
 if(!m?.w14Mode)return;
 $('population32').textContent=format(m.n)+' 个高斯 · '+format(m.n)+' 个神经元';
 $('population32').title='每个高斯对应一个神经元，输入和输出使用同一行号。';
 $('selected32').textContent=result?'选中 '+format(result.ids.length)+' 个高斯':'点击三维表面，直接在命中高斯发放脉冲';
 $('selected32').title=selected?.surface32?'表面行 #'+selected.surface32.row+' · 输入 #'+selected.surface32.row:''
}
const graph29=()=>Plans30.graph(scene());
function opticalCamera29(c,m){
 if(!c||!m||(!m.native&&!extra29()))return c;
 // 3-D only. Reference photo and its indexed ID buffer use catalog K.
 const K=m.intrinsic32?m.intrinsic32.map((f,i)=>f*c.size[i%2]):c.K;
 return {...c,K,trainingSize:m.native?.[c.view]||c.size}
}
function opticalCameras29(sc,m){
 return catalog[sc].map(c=>opticalCamera29(c,m))
}
function stopOptical29(){
 display29=null;$('optics29').hidden=$('parents32').hidden=true;
 $('cameraTitle32').textContent='参考相机';$('cameraTitle32').removeAttribute('title');
 for(const key of ['cameraMode','intrinsic32','optics','geometrySha','appearance','address','parentSha','seedSha','graphSha'])delete cloud.dataset[key]
}
function updateOptical29(){
 const degree=model?.colorDegree??3;
 $('shRender').textContent='SH '+(shOn?degree:0);
 $('shRender').title='当前颜色球谐最高非零阶数为 '+degree+'。按此切换常数颜色，不改变神经元的三阶突触。';
 title31();
 const m=display29,el=$('optics29');
 if(!m){el.hidden=true;return}
 const calibrated=!!m.intrinsic32;
 cloud.dataset.optics=tier32();cloud.dataset.geometrySha=m.geometrySha;
 cloud.dataset.appearance=m.series===31?'v31':extra29()?'v30':'core';
 if(calibrated)cloud.dataset.intrinsic32=JSON.stringify(m.intrinsic32);
 else if(m.w14Mode)cloud.dataset.cameraMode='per-view';
 $('cameraTitle32').textContent=calibrated?'参考图 · 原相机':'参考相机';
 $('cameraTitle32').title=calibrated?'照片、参考图射线和评测使用原相机。自由三维视图使用重建标定。':'';
 title31();
 el.dataset.dense=m.w14Mode?'yes':'no';
 if(m.w14Mode){
  cloud.dataset.address='physical';
  if(direct35())cloud.dataset.graphSha=graph29().graphSha;
  else delete cloud.dataset.graphSha
 }
 el.hidden=!extra29()&&!source29;
 if(extra29()){
  const el=$('opticsNote29');
  const label=m.series===31?'V31 光学':Plans30.usesRay()?'沿用原光学':'基准光学';
  el.textContent=label+' · '+format(m.totalSteps)+' 步 · '+format(m.trainViews)+' 机位'+(calibrated?' · 主屏用标定相机':' · 逐帧标定');
  el.title='光学 SHA-256 '+m.geometrySha
 }
 stats32()
}
// Current SAM2 scenes have one authoritative DC + 45 SH field. The renderer
// waits for that field before the first visible pose. No preview or fallback.
let source29=null;
function statusColor29(state,message){
 if(!source29)return;
 $('optics29').hidden=false;
 $('opticsNote29').textContent=message;$('opticsNote29').dataset.state=state
}
function releaseColor29(){
 const s=source29;
 if(s){
  clearTimeout(s.timer);s.w?.terminate();
  if(s.sh)drawer12?.postMessage({native29:'drop'})
 }
 source29=null;
 delete cloud.dataset.native;delete cloud.dataset.colorTiming
}
function failedColor29(note){
 if(!source29)return;
 const s=source29;
 s.w?.terminate();s.w=null;s.sh=null;s.error=true;s.visible=false;
 cloud.dataset.native='error';
 statusColor29('error',note);fail('无法加载原色 · '+note)
}
function startColor29(){
 const s=source29;
 if(!s||s.error||s.w||s.sh)return;
 if(failed12)return failedColor29('绘制线程不可用');
 if(!drawer12){s.timer=setTimeout(startColor29,40);return}
 const tag=s.m.colorSha;
 statusColor29('loading','正在读取原始颜色球谐');
 cloud.dataset.native='loading';
 try{
  const w=s.w=new Worker('native29.js'),clock=performance.now();
  const active=()=>source29===s&&s.w===w&&s.epoch===epoch;
  w.onerror=e=>{e.preventDefault();if(active())failedColor29('载入失败')};
  w.onmessage=({data})=>{
   if(!active())return;
   if(data.error||data.sha!==tag||s.m.n*3!==data.sh.dc.length||s.m.n*45!==data.sh.books.length||!drawer12){
    failedColor29(data.error||'原色不匹配');return
   }
   w.terminate();s.w=null;
   try{
    drawer12.postMessage({native29:{tag,n:s.m.n,words:data.copy}},[data.copy]);
    s.sh=data.sh;s.clock=clock;
    s.timings={bytes:s.m.packed,download:data.download,decode:data.total-data.download,background:performance.now()-clock};
    statusColor29('pending','原色已校验 · 合成中');queue()
   }catch{failedColor29('合成失败')}
  };
  w.postMessage({scene:scene(),m:s.m})
 }catch{failedColor29('启动失败')}
}
function scheduleColor29(){
 const m=teacher()==='sam2'&&GSN29.colors?.[scene()],field=activePack();
 // All SAM2 decoders on a core scene bind the identical optical field.
 // Reuse its two validated buffers on an idle decoder-only change.
 if(m&&source29?.m===m&&source29.sh&&source29.epoch===epoch&&field?.plySha===m.plySha&&field.geometrySha===m.geometrySha)return;
 releaseColor29();
 if(!m)return;
 if(!field||m.plySha!==field.plySha||m.geometrySha!==field.geometrySha||m.n!==field.n)throw Error('原色与当前模型不匹配');
 source29={m,epoch};startColor29()
}
function commitColor29(visible){
 const s=source29;
 if(!s||s.error||s.visible===visible)return;
 s.visible=visible;
 if(visible){
  if(s.timings&&s.timings.presented==null){
   s.timings.presented=performance.now()-s.clock;
   cloud.dataset.colorTiming=JSON.stringify(s.timings);performance.mark('gsn-native-colour')
  }
  cloud.dataset.native='original';
  statusColor29('original','已恢复原始 DC 与 45 项颜色球谐')
 }
}
function beginOptical29(){
 stopOptical29();
 const base=activePack(),m=Plans30.surface(scene());
 if(m&&direct35()&&(m.n!==graph29().n||m.xyzSha!==graph29().xyzSha||m.geometrySha!==graph29().geometrySha))throw Error('当前表面与 W14 高斯不匹配');
 if(m&&!direct35()&&(m.n!==base.n||m.xyzSha!==base.xyzSha))throw Error('当前表面与神经元地址不匹配');
 display29=m||base;
 scheduleColor29();
 updateOptical29()
}
const lastWave=()=>Math.max(0,(result?.waves.length||0)-1);
const count=()=>viewResult32()?.waves[animation14?lastWave():Number($('wave').value)]||0;
const active=()=> (!busy||knownCloud())&&(!!photo||scene()==='local'&&loaded);
const semantic=()=>!!semanticClass;
const px={z:1,x:0,y:0};
function status(msg,kind='ready'){
 $('state').textContent=msg;$('state').dataset.kind=kind;
 $('progress').hidden=true;$('retry').hidden=kind!=='error'
}
function ready(){
 if(point12){status('点选已记录，等待完整渲染','wait');return}
 if(use28||extra29()){status(version29()+' · '+(count()?'已选 '+format(count()):format(model.xyz.length/3))+' 个高斯');return}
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
 $('exportModel').disabled=!ok||local||!!extra29();
 updateOptical29();
 $('teacher').disabled=local||!!loadingFile||!!extra29();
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
// Restrict the default viewport to the actual calibrated field of view.
 // Resize the entire interaction surface, including the wave overlay.
function frameSensor32(){
 const el=$('cloud-box'),host=el.parentElement;
 const target=scene()!=='local'&&(dense32()||virtual31())&&camera();
 if(!target){
  el.style.removeProperty('width');el.style.removeProperty('height');el.style.removeProperty('margin');
  delete el.dataset.sensor;el.style.removeProperty('transform');
  return
 }
 const [w,h]=dense32()?.native?.[target.view]||target.size;
 const scale=Math.min(host.clientWidth/w,host.clientHeight/h);
 if(!(scale>0))return;
 el.style.width=Math.max(1,Math.round(w*scale))+'px';
 el.style.height=Math.max(1,Math.round(h*scale))+'px';el.style.margin='auto';
 el.dataset.sensor=w+'x'+h
}
if(window.ResizeObserver)new ResizeObserver(frameSensor32).observe($('cloud-box').parentElement);
async function switchView(){
 stop();
 sensorRequest31=null;
 const stamp=++photoVersion,cam=camera(),[w,h]=cam.size;
 frameSensor32();
 photo=undefined;enable();
 $('photo-load').hidden=false;$('photo-load').textContent='正在加载照片';
 pic.width=w;pic.height=h;$('photo-box').style.setProperty('--ratio',w+'/'+h);
 setCamera();photoZoom(1);
 try{
  if(virtual31()){
   title31();$('photo-load').textContent='正在渲染标定视角';
   queue();return
  }
  title31();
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
 if(knownCloud()&&picks)prompts28.draw(ctx,picks[view()],pic.width,pic.height,pic.width/(pic.clientWidth||600),{...px,view:view()});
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
  const pos=coordinates(e);$('position').textContent=(virtual31()?'渲染 (':'原图 (')+pos.x+', '+pos.y+')'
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
let static32=null;
let motionWorker13, motionDisabled13=false, motionBound13, inMotion13, queuedMotion13, preview13;
const motionBasis32=()=>[epoch,sceneSerial,isolated?selection12:0,isolated,shOn].join('/');
function anchorMotion32(){
 // Cache an evenly spaced grid of viewing directions, centred in each
 // angular cell. Real-time perspective always uses the live camera.
 const c=camera(),field=Math.max(Math.PI/8,Math.atan(c.size[0]/(2*c.K[0])));
 const step=Math.PI/Math.ceil(Math.PI/(2*field));
 const iy=Math.round((yaw-static32.yaw)/step),ip=Math.round((pitch-static32.pitch)/step);
 return {yaw:static32.yaw+iy*step,pitch:static32.pitch+ip*step}
}
const motionOwner13=()=>{
 const key=motionBasis32();
 if(!static32||static32.basis!==key||isolated)return key;
 const p=anchorMotion32();
 return [key,p.yaw,p.pitch].join('/')
};
function stopMotion13(){
 static32=null;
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
  if(motionBound13!==owner&&static32?.basis===motionBasis32()&&tier32()==='dense'&&!isolated){
   const t=performance.now();
   const box=Motion32.compact(static32,{...params,...anchorMotion32(),owner,vertices,axes,model,camera:camera(),shOn,zoom,picks,cameras:catalog[scene()]});
   params.compact=box;
   transfer.push(box.origin.buffer,box.vertices.buffer,box.axes.buffer,box.model.rgb.buffer,box.model.opacity.buffer,box.model.coverage.buffer);
   motionBound13=owner;
   cloud.dataset.compactCount32=String(box.origin.length);
   cloud.dataset.compactMs32=(performance.now()-t).toFixed(1)
  }else if(motionBound13!==owner){
   const ids=isolated?viewResult32().ids:null,n=ids?ids.length:vertices.length/3;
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
 const eligible=result&&model.sh&&n===viewResult32().ids.length&&n&&!busy;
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
  const ids=viewResult32().ids.slice();
  const bind=same?null:{vertices,axes,camera:camera(),opacity:model.opacity};
  drawer12.postMessage({...proj,seq,serial,coverage14:'begin',bind,frame,yaw,pitch,ids,isolated},[ids.buffer]);
  // Offline clients may still have a renderer without the optional worker.
  job.timer=setTimeout(()=>{
   if(job===visibility14){cancelCoverage14();noCoverage14=true;queue()}
  },3500)
 }catch(e){acceptCoverage14({seq,error:e.message})}
 return null
}

function reset12(sameDecoderField=false){
 stopIdle32(true);
 const reuse=sameDecoderField&&drawer12&&!running12&&bound12>=0&&source29?.sh&&teacher()==='sam2'&&GSN29.colors?.[scene()]===source29.m;
 if(reuse)source29.epoch=epoch+1;
 else releaseColor29();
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
 if(source29)failedColor29('绘制线程不可用');
 failed12=true;drawer12?.terminate();drawer12=running12=null;bound12=0;queue()
}
// Narrow views use an independent, idle colour refinement. The committed
// full-size ray raster and the camera's click projection are never replaced.
// A new full pose has priority over a running refinement.
let idleTask32=null;
function stopIdle32(interrupt=false){
 if(idleTask32){
  clearTimeout(idleTask32.timer);
  if(idleTask32.idle!=null&&window.cancelIdleCallback)window.cancelIdleCallback(idleTask32.idle);
  idleTask32=null
 }
 if(interrupt&&running12?.quality32){
  cancelCoverage14();
  drawer12?.terminate();drawer12=running12=null;bound12=0
 }
}
function queueIdle32(full,key,source){
 if(idleTask32&&idleTask32.key!==key)stopIdle32();
 const {w,h}=full;
 if(!source||source.quality32||running12||idleTask32||!drawer12||bound12!==sceneSerial||
    tier32()!=='dense'||!shOn||isolated||w>=768||w*h>360000||
    w>=(camera().trainingSize?.[0]||w)||document.hidden||busy||orbiting||point12||playing)return;
 const task=idleTask32={key};
 const run=()=>{
  if(task!==idleTask32)return;
  idleTask32=null;
  if(running12||!drawer12||bound12!==sceneSerial||frameCache12.get(key)!==source||
     cacheKey!==key||busy||playing||point12||orbiting||document.hidden||!loaded||
     active12!==epoch||cloud.dataset.render!=='full')return;
  const serial=sceneSerial,seq=++seq12;
  running12={quality32:true,seq,serial,key,epoch,area:w*h};
  drawer12.postMessage({...full,serial,seq,frame,yaw,pitch,shOn,isolated:false,quality32:true})
 };
 task.timer=setTimeout(()=>{
  if(task!==idleTask32)return;
  if(window.requestIdleCallback)task.idle=window.requestIdleCallback(run,{timeout:500});
  else run()
 },280)
}
function integrateFrame32(job,data){
 const box=frameCache12.get(job.key);
 if(!box||job.serial!==sceneSerial||job.epoch!==epoch||active12!==epoch)return;
 if(data.error||data.raster?.length!==4*job.area){
  box.quality32='failed';return
 }
 box.rgba=data.raster;
 box.quality32='2x';box.qualityMs=data.drawMs;
 if(cacheKey===job.key&&!orbiting&&!busy&&!document.hidden){
  performance.mark('gsn-2x-colour');queue()
 }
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
   if(job.quality32){integrateFrame32(job,data);return}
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
    pitch,yaw,zoom,panX,panY,frame?.x,frame?.y,frame?.z,frame?.d,frame?.f,cloud.clientWidth,cloud.clientHeight,window.devicePixelRatio||1].join('/')
}
function projection12(area,limit){
 // Keep interaction and thumbnail budgets untouched. Only let the completed
 // dense-family view rasterize a native panel, within per-device RAM limits.
 const native=!!dense32()&&limit===1280000;
 const ratio=window.devicePixelRatio||1,ram=navigator.deviceMemory||4;
 const budget=native?(ram>=8?8294400:ram>=4?4194304:2097152):limit;
 const dpr=Math.min(native?ratio:Math.min(1.7,ratio),Math.sqrt(budget/area));
 const w=Math.round(cloud.clientWidth*dpr),h=Math.round(cloud.clientHeight*dpr);
 // The rounded canvas has slightly different horizontal and vertical pixel
 // pitches. Both focal lengths must scale with their own axis.
 const {K,size}=camera(),align=(tier32()==='dense'||virtual31())&&!frame.f;
 const f=frame.f?frame.f*Math.min(w,h):K[0]*(align?w/size[0]:Math.min(w/size[0],h/size[1]));
 const scale32=align?h*size[0]/(w*size[1]):1;
 return {w,h,dpr,focal:f,dx0:w*(.5+panX),dy0:h*(.5+panY),size:3,scale32}
}
function getFrame12(proj,key,nativeTag=null,reference=false){
 if(running12?.quality32&&running12.key!==key)stopIdle32(true);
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
  const transfer=primed?[bind.vertices.buffer,bind.axes.buffer,bind.model.sh.dc.buffer,bind.model.sh.books.buffer,...(bind.model.sh.codes?[bind.model.sh.codes.buffer]:[]),bind.model.opacity.buffer]:[];
  prime14=null;
  running12={seq,epoch,serial,key,area:proj.w*proj.h};
  try{
   drawer12.postMessage({...proj,serial,seq,bind,frame,yaw,pitch,shOn,isolated,nativeTag,ids:isolated?viewResult32().ids:null,
      ...(reference?{frame:{x:0,y:0,z:1,d:1},yaw:0,pitch:0,isolated:false,ids:null,shOn:true}:{})},transfer);
   bound12=identity
  }catch(e){fail12(e)}
 }
 return null
}
// Reuse the existing renderer and its in-memory geometry. Evaluate
// only the requested pose, independently of the displayed selection.
function reference31(nativeTag,owner){
 if(!loaded||!picks||photo||!virtual31())return;
 const cam=camera(),[w,h]=cam.size,[fx,,cx,cy]=cam.K;
 const key=['sensor31',owner,cam.view,nativeTag].join('/');
 const job={w,h,focal:fx,dx0:cx,dy0:cy,size:3,scale32:1};
 let data;
 if(!failed12)data=getFrame12(job,key,nativeTag,true);
 else{
  const raster=new Uint8ClampedArray(w*h*4),idbuf=new Int32Array(w*h);
  W10.draw({...job,frame:{x:0,y:0,z:1,d:1},yaw:0,pitch:0,isolated:false,model,vertices,axes,buckets,nextDepth,
     dominant:new Float32Array(w*h),accum:new Float32Array(w*h*4),idbuf,raster,camera:cam});
  data={rgba:raster,ids:idbuf}
 }
 if(!data)return;
 const image=document.createElement('canvas');image.width=w;image.height=h;
 image.getContext('2d').putImageData(new ImageData(data.rgba,w,h),0,0);
 for(const c of Views31[scene()])delete picks[c.view];
 picks[cam.view]=data.ids;
 photo=image;$('photo-load').hidden=true;title31();enable();paint();
 const next=sensorRequest31;sensorRequest31=null;
 if(next&&next.point.view===cam.view&&next.epoch===epoch){
  queueMicrotask(()=>{if(next.epoch===epoch&&photo===image)decode(next.point,next.shot,next.mode)})
 }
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
  const ids=viewResult32().ids,m=Math.min(ids.length,10000),step=ids.length/m,p=new Float32Array(m);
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
 pitch=yaw=0;homeDistance35()
}
function drawSplats(w,h,focal,dx0,dy0,size,quick){
 if(!quick&&model.sh){
  const renderModel=shOn?model:{...model,sh:{...model.sh,levels:0}};
  const c=camera(),K=c.K.slice();
  if((tier32()==='dense'||virtual31())&&!frame.f)K[1]*=h*c.size[0]/(w*c.size[1]);
  return W10.draw({w,h,focal,dx0,dy0,size,frame,yaw,pitch,model:renderModel,isolated,ids:viewResult32()?.ids,vertices,axes,buckets,nextDepth,dominant,accum,idbuf,raster,camera:{...c,K}})
 }
 const cs=Math.cos(yaw),sn=Math.sin(yaw),ct=Math.cos(pitch),st=Math.sin(pitch);
 const ca=st*sn,cb=st*cs,cc=ct*sn,cd=ct*cs;
 const {x:X,y:Y,z:Z,d}=frame,near=.015*d,ids=isolated?viewResult32().ids:null;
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
 const owner=scene()==='local'?'ply'+epoch:[scene(),teacher(),activePack()?.plySha,cloudKind,display29?.geometrySha].join(':');
 const key=[owner,view(),shOn,full.w,full.h,isolated?selection12:0,pitch,yaw,full.focal,full.dx0,full.dy0,
    full.size,x,y,z,d,f,model.preview?'preview':'full'].join('/');
 const async12=!failed12&&!orbiting&&!model.preview&&!!model.sh;
 if(source29&&!source29.sh){cloud.dataset.render='pending';return}
 const nativeTag=source29?.sh?source29.m.colorSha:null;
 const opticalKey=nativeTag?key+'/native/'+nativeTag:key;
 const targetFrame=async12?getFrame12(full,opticalKey,nativeTag):null;
 const exact=targetFrame;
 const pending=async12&&!exact&&!failed12,quick=orbiting||pending;
 const {w,h,dpr,focal,dx0,dy0,size}=quick?projection12(area,130000):full;
 if(!w||!h)return;
 const desired=quick?'fast/'+sceneSerial+'/'+key:opticalKey;
 // Avoid a transient, uniformly decimated field before the first real pose.
 if(pending&&!orbiting&&!isolated&&(!$('empty').hidden||tier32()==='dense'&&static32?.basis!==motionBasis32())){
  cloud.dataset.render='pending';return
 }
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
 if(knownCloud()&&!quick&&!model.preview)prompts28.draw(cctx,idbuf,w,h,dpr,null,
    !isolated&&Plans30.usesRay()&&prompts28.points().length?Rays31.viewport(camera(),full,frame,yaw,pitch,0,0):null);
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
 if(complete){
  cloud.dataset.dpr32=dpr.toFixed(4);
  cloud.dataset.sh32=String(shOn?(model.colorDegree??3):0);
  cloud.dataset.integration=exact?.quality32||'native';
  if(exact?.qualityMs)cloud.dataset.integralMs=exact.qualityMs.toFixed(2);
  else delete cloud.dataset.integralMs;
  if(exact&&tier32()==='dense'&&!isolated&&static32?.key!==opticalKey){
   static32={basis:motionBasis32(),key:opticalKey,ids:exact.ids,w,h,yaw,pitch,zoom};
   motionBound13=null
  }
  reference31(nativeTag,owner);
  if(!virtual31()||photo)queueIdle32(full,opticalKey,exact)
 }else{delete cloud.dataset.dpr32;delete cloud.dataset.sh32;delete cloud.dataset.integration;delete cloud.dataset.integralMs}
 if(complete&&source29)commitColor29(!!(nativeTag&&targetFrame));
 if(!complete)clearFront14();
 if(complete&&!animation14&&result&&Number($('wave').value)<lastWave())front14(Number($('wave').value));
 if(complete&&picture12!==epoch){picture12=epoch;performance.mark('gsn-full')}
 if(point12){
  if(point12.pose!==viewKey12()){
   point12=null;if(loaded&&!busy)ready()
  }else if(complete&&(!busy||knownCloud())&&loaded){
   const p=point12;point12=null;pick12(p)
  }
 }
 if(shot12){
  if(shot12!==viewKey12())shot12=null;
  else if(complete&&cloud.dataset.coverage14!=='pending'){shot12=null;capture12()}
 }
}
function move(){
 stopIdle32(true);
 cancelCoverage14();
 finish14();
 orbiting=true;clearTimeout(settleTimer);
 settleTimer=setTimeout(()=>{orbiting=false;queue()},85)
}
function queue(){
 if(paintScheduled)return;
 paintScheduled=true;requestAnimationFrame(()=>{paintScheduled=false;plot()})
}
function homeDistance35(){
 if(!model||!vertices)return;
 finish14();fit();panX=panY=0;zoom=1;
 canvasZoom32();queue()
}
function magnify(z,e){
 if(!frame||!vertices||!model||!(z>0))return;
 const next=clamp(z,.08,24);
 if(zoom===next)return;
 const r=cloud.getBoundingClientRect();
 if(!(r.width>0&&r.height>0))return;
 const u=e?clamp((e.clientX-r.left)/r.width,0,1):.5;
 const v=e?clamp((e.clientY-r.top)/r.height,0,1):.5;
 const area=cloud.clientWidth*cloud.clientHeight;
 const cam=camera();
 if(!area||!cam)return;
 const {w,h,focal,dx0,dy0,scale32}=projection12(area,model.preview?330000:1280000);
 const fx=focal,fy=focal*cam.K[1]/cam.K[0]*scale32;
 if(!(fx>0&&fy>0))return;
 const rx=(u*w-dx0)/fx,ry=(v*h-dy0)/fy;
 const sn=Math.sin(yaw),cs=Math.cos(yaw),st=Math.sin(pitch),ct=Math.cos(pitch);
 const {x,y,z:Z,d}=frame;
 const near=isolated?1e-7:.2;
 // Only an exact, pose-matched front buffer may supply a depth. During a
 // continuous wheel gesture the last anchor plane advances with the camera.
 let depth=d;
 if(active12===epoch&&frameStamp18===viewKey12()&&cloud.dataset.render==='full'&&
    idbuf?.length===w*h&&w===cloud.width&&h===cloud.height){
  const id=idbuf[Math.min(h-1,Math.floor(v*h))*w+Math.min(w-1,Math.floor(u*w))];
  if(id>=0&&3*id+2<vertices.length){
   const k=3*id;
   const hit=-ct*sn*(vertices[k]-x)+st*(vertices[k+1]-y)+ct*cs*(vertices[k+2]-Z)+d;
   if(Number.isFinite(hit)&&hit>near)depth=hit
  }
 }
 if(!(depth>0&&Number.isFinite(depth)))return;
 // Keep the focal length and principal point constant. In camera coordinates
 // the eye moves by step*(rx,ry,1), so points at different depths have
 // different magnification, and the chosen point stays on its viewing ray.
 const rest=Math.max(Math.min(depth,near*1.02),depth*(zoom/next)),step=depth-rest;
 if(!step)return;
 const dz=depth-d,X=step*rx,Y=step*ry;
 const moved={...frame,x:x+cs*X+st*sn*Y-ct*sn*dz,
     y:y+ct*Y+st*dz,z:Z+sn*X-st*cs*Y+ct*cs*dz,d:rest};
 if(![moved.x,moved.y,moved.z,moved.d].every(Number.isFinite))return;
 move();frame=moved;
 zoom=clamp(zoom*depth/rest,.08,24);
 if(Math.abs(zoom-1)<1e-9)zoom=1;
 canvasZoom32();queue()
}
function click3d(e){
 const shot=performance.now();finish14();
 if(!model||busy&&!knownCloud())return;
 clearTimeout(settleTimer);orbiting=false;
 const b=cloud.getBoundingClientRect();
 if(e.clientX<b.left||e.clientX>=b.right||e.clientY<b.top||e.clientY>=b.bottom)return;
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
 if(x<0||x>=w||y<0||y>=h)return;
 let seed=-1,dist=Plans30.usesRay()||dense32()?1:49;
 for(let v=Math.max(0,y-6);v<=Math.min(h-1,y+6);v++)for(let u=Math.max(0,x-6);u<=Math.min(w-1,x+6);u++){
  const d=(x-u)**2+(y-v)**2;
  if(d<dist&&idbuf[v*w+u]>=0){dist=d;seed=idbuf[v*w+u]}
 }
 if(seed<0&&(!Plans30.usesRay()||isolated)){status('未命中高斯，请点击可见表面');return}
 $('example').value='custom';
 const screen={u,v,view:view(),frame:{...frame},pitch,yaw,zoom,panX,panY,w,h,x,y,projection:'dolly35',normalizedK:display29?.intrinsic32};
 const proj=projection12(cloud.clientWidth*cloud.clientHeight,1280000);
 if(proj.w!==w||proj.h!==h){status('视图尺寸已变化，请重新点选');return}
 const ray31=Rays31.viewport(camera(),proj,frame,yaw,pitch,x,y);
 decode({seed,screen,repick,ray31},shot,mode)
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
 if(pinch){
  const next=zoom*distance()/pinch;
  const [a,b]=pointers.values();
  magnify(next,{clientX:(a[0]+b[0])*.5,clientY:(a[1]+b[1])*.5})
 }else if(pointers.size===1){
  move();
  if(clicked?.pan){panX+=dx/cloud.clientWidth;panY+=dy/cloud.clientHeight;canvasZoom32()}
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
cloud.onwheel=e=>{
 e.preventDefault();
 const step=e.deltaMode===1?16:e.deltaMode===2?cloud.clientHeight:1;
 magnify(zoom*Math.exp(clamp(-e.deltaY*step*.0017,-1,1)),e)
};
const outer32=$('cloud-box').parentElement;
outer32.addEventListener('wheel',e=>{
 if(e.target===outer32){e.preventDefault();magnify(zoom*Math.exp(clamp(-e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?cloud.clientHeight:1)*.0017,-1,1)))}
},{passive:false});
$('plus').onclick=()=>magnify(zoom*1.33);$('minus').onclick=()=>magnify(zoom/1.33);
$('reset').onclick=pose;$('home').onclick=homeDistance35;
$('shRender').onclick=()=>{
 finish14();
 shOn=!shOn;updateOptical29();$('shRender').setAttribute('aria-pressed',String(shOn));queue()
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
  const {waves,ids}=viewResult32();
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
 result=data;index32();
 $('wave').max=String(lastWave()||1);
 $('ms').textContent=ms10(data.ms);
 show(lastWave());enable();ready()
}
function decode(point,shot=performance.now(),mode='single'){
 if(queuedTime18?.point===point)shot=queuedTime18.shot;
 if(queuedTime18?.point===point)mode=queuedTime18.mode;
 queuedTime18=null;
 point12=null;
 if(!point||busy&&!knownCloud())return;
 if(!loaded){queued=point;queuedTime18={point,shot,mode};status('已记录点选，正在载入传播图','wait');return}
 if(point.seed==null&&!picks?.[point.view]&&point.view===view()&&virtual31()){
  sensorRequest31={point,shot,mode,epoch};status('按标定机位计算点击射线','wait');queue();return
 }
 sensorRequest31=null;
 if(point.seed==null&&!picks?.[point.view]){status('请重新点击当前机位');return}
 const seed=point.seed??picks[point.view][point.y*lookup31(scene(),point.view).size[0]+point.x];
 if(seed<0&&!Plans30.usesRay()){status('射线未命中，请点击可见表面');return}
 if(knownCloud()){
  if(point.view!=null&&!point.screen){
   const cam=lookup31(scene(),point.view);
   point={...point,ray31:Rays31.photo(cam,point.x,point.y)}
  }
  if(extra29())point=Lineage32.point(display29,seed,{...point,sensorSha:display29.geometrySha});
  prompts28.input(seed,point,mode,shot);
  return
 }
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
 if(!data.ids.length||data.waves[0]!==Math.max(1,Lineage32.effective(prompts28.points()).filter(r=>r.label).length)||data.waves.at(-1)!==data.ids.length)throw Error('未收到有效的传播结果');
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
 $('seed').textContent=data.merge?'多点 · 末个正点 #'+data.seed:(selected.view===undefined?'三维':'相机 '+selected.view+' · ('+selected.x+', '+selected.y+')')+' · 种子 '+data.seed;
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
 Spine28.preview();$('retention29').hidden=true;$('inspect14').textContent='三维球谐';
 semanticClass=0;drawFan();
 $('pulseMs').textContent=$('rate').textContent=$('semMs').textContent='—';
 $('trace').textContent=$('ranking').textContent='';
 $('projectionName').hidden=!knownCloud()||!!extra29();$('semBox').hidden=!!extra29()||!labels&&!knownCloud();
 sequence18++;pending18=false;
 $('ranking').title='';$('semMs').title='';
 $('className').textContent='点选识别类别';
 $('evidence').textContent=labels?'按所选高斯的文件标签统计':'';
 ready18();
 $('exportFeature').hidden=!knownCloud()||!!extra29()||!records.length;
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
 if(data.synapse?.axes)$('inspect14').textContent='球谐突触';
 const el=$('retention29'),r=data.retention;
 el.hidden=!knownCloud();
 el.textContent=r?r.updates?'保留率 ρ '+r.mean.toFixed(3)+' · 范围 '+r.low.toFixed(3)+'–'+r.high.toFixed(3):'保留率 ρ — · 无跨拍更新':
   (data.rho??data.events?.decay)!=null?'基础保留率 ρ '+(data.rho??data.events.decay).toFixed(3):'';
 el.title=r?'仅统计已有旧电位且未被上界剪枝的 '+format(r.updates)+' 次接收更新。显示平均保留率与范围。':use28?'当前场的固定跨拍保留率':'W14 的基础时间系数。每个神经元再根据局部双向支持计算实际保留率。';

 if(data.free30){
  const f=data.synapse;
  $('shActual').textContent='三阶方向核 · '+f.total_out+' 条出边 · ρ '+data.rho.toFixed(3);
  el.textContent='保留率 ρ '+data.rho.toFixed(3)+' · 停止 '+format(data.block);
  el.title='本场学习的保留率。停止数统计所有正负点的上界抑制并集。';
  const dt=data.propagate_ms??data.ms,rate=dt>0?(data.ids.length-data.waves[0])*1000/dt:null;
  $('pulseMs').textContent=ms10(dt);
  $('pulseMs').title=data.propagate_ms==null?'本机传播解码，含提示初始化':'仅脉冲传播';
  $('rate').textContent=rate==null?'—':(rate>=10000?(rate/1e4).toFixed(1)+' 万':format(Math.round(rate)))+' 点/秒';
  $('trace').textContent='同拍 '+format(data.same)+' · 跨拍 '+format(data.cross)+' · 触达 '+format(data.touched);
  $('trace').title='本次脉冲事件 '+format(data.events);
  Spine28.preview(data.synapse);
  if($('name18').checked)recognize18(data);
  return
 }
 $('pulseMs').title='';
 const dt=data.propagateMs,rate=dt>0?(data.merge?data.events.same+data.events.cross:data.ids.length-1-(data.events?.terminal||0))*1000/dt:null;
 $('pulseMs').textContent=ms10(dt);
 $('rate').textContent=rate==null?'—':(rate>=10000?(rate/1e4).toFixed(1)+' 万':format(Math.round(rate)))+' 点/秒';
 $('trace').textContent=data.events?'同拍 '+format(data.events.same)+' · 跨拍 '+format(data.events.cross)+' · 只收 '+format(data.events.terminal||0)+' · 停止 '+format(data.events.stop):'';
 if(data.events)$('shActual').textContent='三阶方向核 · 基础衰减 ρ = '+data.events.decay.toFixed(3);
 if(data.merge){
  $('trace').textContent='各路合计 · '+$('trace').textContent+' · 合并 '+ms10(data.merge.ms);
  $('trace').title='正负提示独立传播，合并后保留正点先到的高斯。同拍冲突时优先排除。各路统计含重复访问。'
 }else $('trace').title='';
 if(data.synapse?.mode==='W14'){
  const f=data.synapse;
  drawFan({...data,synapse:{...f,...f.outgoing}});
  Spine28.preview(f)
 }else drawFan(data);
 if(labels){
  const counts=new Uint32Array(256);
  for(const i of data.ids)counts[labels[i]]++;
  const k=counts.indexOf(Math.max(...counts));
  $('className').textContent=classes[k].zh;$('evidence').textContent='本地 PLY · 选区占比 '+(100*counts[k]/data.ids.length).toFixed(1)+'%';
  semanticClass=k;paint();queue();ready()
  }else if(knownCloud()&&!extra29()){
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
 $('classOpt18').hidden=!knownCloud()||!!labels||!!extra29();$('budget18').hidden=true;
 if(!knownCloud()||labels||extra29())return;
 const on=$('name18').checked;
 $('nameLabel29').textContent=use28?'选后语义 · SAM2':'实时语义';
 $('projectionName').textContent=use28?(on?'独立 SAM2 · 32 维 → MLP → 159 类':'仅运行原生 SAM2 实例分割'):on?'点击后识别 · 32 维 → MLP → 159 类':'仅实例 · 不运行语言头';
 $('className').textContent=on?'点选识别类别':'点选三维实例';
 $('evidence').textContent=use28?'分割使用冻结的 SAM2 特征。选后另取同源的 32 维特征，语言头曾以 RADIO 对齐。类别只描述选区。':on?provenance18():'保留本模型的三维特征和传播结果';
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
   sourceFeatureSha:pack.featureSha,plySha:pack.plySha,headSha:null,gate:use28?variant28():'self12',events:data.events,
   synapseSha:use28?null:BOOT.packs[scene()+'-'+teacher()+'-syn'].sha,backbone:pack.backbone,
   variant:use28?variant28():'W14',...(Plans30.usesRay()?{rawPrompts:prompts28.points().map(r=>({id:r.rawId,label:r.label,ray:r.point.ray31}))}:{}),instanceRelease:version29(),...(data.hierarchy?{hierarchy:data.hierarchy}:{}),prompts:prompts28.points().map(({id,label})=>({id,label})),
   namer:use28?'optional W14/SAM2 postselection':'own W14',instanceFeatureDim:use28?576:32,instanceSourceSha:use28?data.token_sha:pack.featureSha,
   instanceSha:data.sha??null,merge:data.merge,
   ...(data.consensus?{consensus:data.consensus}:{}),
   ...(Plans30.usesRay()?{rayMs:data.ray_ms,geometryMs:data.geometry_ms,opticsSha:data.optics_sha}:{}),
   direction:gate11?.direction,gateThreshold:data.seedThreshold,gateLow:data.twoThreshold,keyMs:data.anchorMs,
   steps:data.waves.length-1,instanceMs:data.ms,propagateMs:data.propagateMs??data.propagate_ms,poolingMs:data.pooled.ms,semanticMs:null,
   classifier:'disabled',release:18}
}
async function recognize18(data){
 const serial=++sequence18,stamp=epoch,key=scene()+'-'+teacher();
 const live=()=>stamp===epoch&&serial===sequence18&&key===scene()+'-'+teacher()&&data===result&&!busy;
 let nameLoad=0;
 if(use28){
  if(!$('name18').checked)return;
  pending18=true;$('save').disabled=true;$('className').textContent='选后独立命名中';
  if(!data.pooled){
   try{
    const raw=await poolSelection29(data.ids);
    if(!live())return;
    data.pooled=raw.pooled;nameLoad=raw.load
   }catch(e){
    if(live()){
     pending18=false;enable();$('className').textContent='类别未确定';$('evidence').textContent=e.message;
    }
    return
   }
  }
 }
 const row=sample18(data);
 row.nameFieldLoadMs=nameLoad;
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
   const entire=early?hit.ms:finished-started+data.pooled.ms+nameLoad;
   if(clock){
     Object.assign(row,{replay:!!clock.replay,pickMs:clock.replay?null:clock.pick,setupMs:clock.replay?clock.pick:null,workerReturnMs:clock.arrived-clock.send,rayToSelectionMs:clock.arrived-clock.shot,rayToClassMs:total});
     $('budget18').firstElementChild.textContent=clock.replay?'切换 → 类别':'射线 → 类别';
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
   $('evidence').textContent=(use28?'独立 W14 SAM2 · RADIO 对齐':provenance18())+' · 分差 '+hit.gap.toFixed(4);
   $('read18').hidden=false;
   $('stage18').textContent=(clock?(clock.replay?'准备模型 ':'射线拾取 ')+ms10(clock.pick)+'，发出任务到收到三维选区 '+ms10(row.workerReturnMs)+'。':'')+(use28?'W14 SAM2 场读取 '+ms10(nameLoad)+'。':'')+'选区 '+format(hit.seen)+' 个有效高斯 → 32 维池化 '+ms10(data.pooled.ms)+' → 128 维 ReLU 和跳连 → 1536 维向量 '+ms10(hit.mlpMs)+' → 159 类得分 '+ms10(hit.linearMs)+'。权重就绪 '+ms10(inputReady-started)+'，语义合计 '+ms10(entire)+'。'+(clock?'总时间从本次操作到类别可用，含实例解码和线程传输，切换版本时含载入时间，不含后续绘制。目标约 100 ms。':'');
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
 if(!knownCloud()||labels||extra29())return;
 named29[use28?'external':'archive']=$('name18').checked;
 if(use28&&!$('name18').checked)stopNamer29();
 ++sequence18;pending18=false;semanticClass=0;
 $('ranking').textContent='';$('semMs').textContent='—';ready18();enable();
 if(loaded&&!busy&&result){
   paint();queue();ready();
   if(use28)delete result.clock18;
   if(!use28||$('name18').checked)recognize18(result)
 }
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
$('isolate').onclick=()=>{
 if(!count())return;
 isolated=!isolated;pose();enable()
};
$('allCloud').onclick=()=>{
 if(isolated){isolated=false;pose()}
 clear();$('example').value='custom';ready()
};
function methods(){
 cameraMenu31(scene());
 const m=Plans30.now();
 if(use28){
  $('shActual').textContent='三阶方向核 · 16 个邻点';
  $('policyDetail').textContent='冻结的 SAM2 编码器特征决定各方向的响应。16 个方向共同生成三阶核。仅近邻消融切断 4 条远程边，保留原方向核。仅同拍消融令电位保留率为零，前一拍的脉冲仍可到达。'
 }else if(m.graph){
  $('policyDetail').textContent='均衡版使用训练视角的 SAM2 掩码学习突触和时序接收参数。三阶核调制到达电流，保留电位参与下一拍判断。'
 }
 document.body.dataset.decoder=Plans30.key();
 $('recipe29').textContent=m.id==='V31R'||m.id==='V31C'?'SAM2 · 冻结特征 · 无掩码事后试验':use28?'SAM2 · 冻结特征 · 无掩码训练':extra29()?version29()+' · 训练机位 SAM2 掩码监督':(['sam1','sam2'].includes(teacher())?'W14 · 历史掩码监督':'W14 · 历史特征分区');
 $('recipe29').title=use28?'解码时只读取当前场景的 SAM2 特征和本模型的脉冲网络':extra29()?'物理行直连。仅做实例分割，无匹配的类别头。':'定版对照，语义在点击之后计算';
 $('recipe29').dataset.legacy=String(!use28);
 $('method').replaceChildren(new Option(use28||extra29()?$('decoder28').selectedOptions[0].text:choices.confirm[0],use28?'scale':'confirm'));
 const note=m.id==='V33'?'同一组射线可以得到部件、中层和整体三个范围。自动和学习评分均逐个判断正负点的层级，手动模式统一指定。切换层级会用原提示重新传播，无需再点物体。':m.id==='V32C'?'根据训练视角中的冻结 SAM2 特征估计点击位置的响应广度。接收端结合响应广度、方向突触 W、偏置 B 和保留电位决定是否发放。':m.id==='V32B'?'不同训练视角共同约束方向突触 W 和接收偏置 B。接收端根据局部特征反差校正抑制，再结合当前和保留的电位判断是否发放。':m.id==='V32'?'用不同训练视角下的响应联合学习方向突触 W 和接收偏置 B。点选时按同拍与跨拍电位决定是否继续发放。':m.id==='V31C'?'互补视角学习条件响应，用局部与全场响应之差代替纹理能量。大物体漏分减少，小物体易误选。':m.id==='V31R'?'此为事后试验，训练时用压缩后的单脉冲响应 1/2 作参考，并联合读出全局能量与局部尺度。':m.id==='Instant'?'仅同拍消融将跨拍电位清零。':m.id==='Short'?'仅近邻消融限制转发范围，保留原方向核。':'同拍输入不足时，后续输入可与保留电位一起触发发放。';
 $('description').textContent=use28?(m.release===33||m.release===32?note:choices.scale[1]+note):extra29()?'三阶方向突触、时间门和末端读出均在本场学习。正负点独立传播，按首到拍次合并。':choices.confirm[1]
}
// At most one additional scene on a desktop. Keep the exact scene-specific
// graph in its own worker, and discard it after an idle minute.
let dormant12,workerScene12,resumed12;
let directCache35;
function closeDirect35(){
 if(!directCache35)return;
 clearTimeout(directCache35.timer);directCache35.worker.terminate();directCache35=null
}
function changeScene(first=false){
 closeDirect35();
 // Release the previous surface and address owner before switchView enables
 // the controls. The selected scene key already belongs to the next map.
 carry29=null;stopNamer29();stopOptical29();
 previous14=prime14=pending14=null;
 exitLocal();scope29();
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
 cameraMenu31(sc,hint&&params.has('view')&&!!additional31(sc,v));
 const vc=hint&&params.has('view')&&lookup31(sc,v);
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
 if(extra29()&&!use28){
  $('modelName').textContent=extra29().source+' · '+catalog[sc].length+' 参考机位';
  $('finger').textContent='SAM2 · 32 维冻结特征 · 高斯直连';
  $('finger').title=version29()+' 权重 SHA-256 '+graph29()?.sha
 }
 if(use28){
  $('modelName').textContent=extra29()?extra29().source+' · '+catalog[sc].length+' 参考机位':'SAM 2.1 · Hiera L';
  $('finger').textContent='SAM2 · 576 维 · 冻结特征';
  $('finger').title='浏览器几何 SHA-256 '+(display29?.geometrySha||desc.geometrySha);
  return
 }
 
 $('shActual').textContent='三阶方向核参与传播 · 曲面为出边投影';
 $('policyDetail').textContent='每个高斯沿 12 个近邻、补充的反向边与组内远端边传播。三阶球谐核按方向调制局部输入。当前输入不足时，神经元可利用逐拍衰减的记忆。即使输入饱和也无法越过阈值时，停止接收。';
}
const wants28=()=>teacher()==='sam2'&&!!Plans30.now().api&&!matchingFile;
function bind(first,query,switching=false){
 sensorRequest31=null;
 const keepOptics=switching&&extra29()&&loaded&&display29?.geometrySha===model?.geometrySha&&display29===Plans30.surface(scene())&&picks;
 use28=wants28();
 stopNamer29();
 $('name18').checked=!extra29()&&named29[use28?'external':'archive'];
 if(worker&&worker.scale28!==use28){
  if(keepOptics&&use28&&workerScene12===scene()&&navigator.deviceMemory>=8&&!busy){
   closeDirect35();worker.onmessage=worker.onerror=null;
   directCache35={scene:scene(),worker,timer:setTimeout(closeDirect35,45000)}
  }else worker.terminate();
  if(keepOptics&&!use28&&directCache35?.scene===scene()){
   clearTimeout(directCache35.timer);resumed12=directCache35.worker;directCache35=null
  }
  worker=null;previous14=pending14=null;first=true
 }
 if(use28&&worker&&workerScene12!==scene())first=true;
 if(use28&&query?.seed!=null&&!query.screen)query=null;
 prompts28.start();
 flight18=null;
 reset12(switching);worker12();
 const sc=scene(),t=teacher(),stamp=++epoch;
 loaded=busy=false;labels=picks=null;queued=query;
 if(virtual31()&&!keepOptics){
  photo=undefined;$('photo-load').hidden=false;$('photo-load').textContent='正在渲染标定视角'
 }
 if(keepOptics){active12=epoch;updateOptical29();queue()}
 else{
  clearFront14();cctx.clearRect(0,0,cloud.width,cloud.height);idbuf=null;frameStamp18='';
  $('empty').hidden=false;$('empty').textContent='正在加载三维场景';
  beginOptical29()
 }
 modelInfo(sc,t);
 if(isolated){isolated=false;pose()}
 clear();methods();
 status(first?'正在读取场景':'正在更换模型','wait');
 latent=null;mlpBytes=null;gate11=null;
 try{
  if(first){worker?.terminate();worker=resumed12||new Worker(extra29()?'dataset29.js':use28?'geometry28.js':'worker29.js');worker.scale28=use28;if(resumed12)first=false;resumed12=null;workerScene12=sc}
  const current=worker;
  const reusable=previous14?.model.teacher===t?previous14:null;
  current.onerror=e=>{if(stamp===epoch)fail(e.message||'无法启动解码线程')};
  current.onmessage=({data})=>{
   if(stamp!==epoch||worker!==current)return;
   if(data.ticket!=null){
    if(waiting29?.ticket===data.ticket){
     const pending=waiting29;waiting29=null;
     if(data.type==='result')pending.resolve(data);
     else pending.reject(Error(data.message||'W14 传播失败'))
    }
    return
   }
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
     if(extra29()&&!use28&&data.networkSha!==graph29()?.sha)throw Error('W14 模型与当前场景不符');
     if(!model||model.preview||data.n!==model.xyz.length/3||data.teacher!==t)throw Error('场景和模型不匹配');
     mlpBytes=data.head;gate11=data.policy;
     cloud.dataset.loading=JSON.stringify({...data.timing,hit:data.cached,engine:data.engine});
     if(!use28){
      if(!mlpBytes||mlpBytes.byteLength!==(t==='radio'?264836:0)||!gate11)throw Error('点云与三维读出不匹配');
      $('shActual').textContent='三阶方向核 · 基础衰减 ρ = '+gate11.rho.toFixed(3)
     }
     latent=null;
     if(keepOptics&&data.reuseOptics!==display29.geometrySha)throw Error('重建缓存与分割版本不一致');
     picks=keepOptics||data.picks;engine=data.engine||'js';loaded=true;
     if(!use28)prompts28.ready();
     if(use28||extra29())$('semBox').dataset.weights='off';
     else{$('semBox').dataset.weights='loading';prepare18(sc+'-'+t,mlpBytes)}
     enable();ready();paint();queue();
     performance.mark('gsn-ready');
     
     const request=queued;queued=null;
     const saved29=carry29;carry29=null;
     if(saved29&&saved29.scene===sc&&t==='sam2'&&!request){
      prompts28.restore(Lineage32.rebind(saved29.history,display29),saved29.at)
     }else if(request?.screen){
       const q=request.screen;
       if(view()!==q.view){$('view').value=String(q.view);switchView()}
       frame={...q.frame};pitch=q.pitch;yaw=q.yaw;zoom=q.zoom;panX=q.panX;panY=q.panY;
       canvasZoom32();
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
  const manifest=extra29()?{[sc+'-sam2']:display29}:BOOT.packs;
  const request={type:first?'load':'teacher',scene:sc,teacher:t,manifest,cameras:extra29()?opticalCameras29(sc,display29):catalog[sc],file:owned?.file,view14:virtual31()?catalog[sc][0].view:view(),display14:owned?null:reusable?.model.owner14};
  if(keepOptics)request.displaySha=display29.geometrySha;
  if(extra29()){request.xyzSha=display29.xyzSha;request.n=display29.n;request.geometrySha=display29.geometrySha}
  if(!use28&&extra29()){
   request.network=graph29();
   request.xyzSha=graph29().xyzSha
  }
  if(pending14?.worker===current)pending14.next=request;
  else{pending14={worker:current};current.postMessage(request)}
 }catch(e){fail(e)}
}
$('scene').onchange=()=>changeScene();
$('teacher').onchange=()=>{
 follow31=teacher()==='sam2'?retained31(Plans30.key()):'';
 if(teacher()!=='sam2'&&retained31($('decoder28').value))$('decoder28').value='w14';
 carry29=null;bind(!worker||workerScene12!==scene()||!loaded&&pending14?.worker!==worker,queued||(point12?.repick?{screen:{u:point12.u,v:point12.v,view:view(),frame:{...frame},pitch,yaw,zoom,panX,panY}}:selected))};
$('decoder28').onchange=()=>{
 follow31=retained31(Plans30.key());
 if(extra29()&&!follow31)extChoice30=Plans30.key();
 if(!use28||!wants28()||!worker||workerScene12!==scene()||(extra29()&&display29!==Plans30.surface(scene()))){
  // SAM2 uses the same verified PLY row order for both decoder families.
  // Transfer only the signed prompts, not the selected set or class scores.
  const history=prompts28.history();
  if(history.length)carry29={scene:scene(),history,at:performance.now()};
  bind(true,carry29?null:queued,true);return
 }
 // Do not re-pick or reload geometry across ablation modes. Keep the camera and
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
 a.download=name||[scene(),teacher(),use28?version29()+'-'+variant28():semantic()?'class'+semanticClass:method(),result?.seed??'all','wave'+$('wave').value,'view'+view()].join('-')+'.'+ext;
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000)
}
$('save').onclick=()=>{
 if(pending18||busy||!result)return;
 stop();if(result&&Number($('wave').value)!==lastWave())show(lastWave());
 const {xyz,rgb,originalIds}=model,sem=semantic(),stride=sem?23:19;
 const n=count();
 const used=sem?[semanticClass]:[];
 const names=used.map(k=>'comment class '+k+' '+classes[k].en.replace(/[^\x20-\x7e]/g,' '));
 if(extra29()&&display29)names.push('comment active_geometry_sha256 '+display29.geometrySha);
 if(Plans30.usesRay())names.push('comment uncorrected_gaussians '+prompts28.points().map(r=>(r.label?'+':'-')+r.rawId).join(' '));
 if(extra29())names.push('comment surface_hits '+prompts28.points().map(r=>(r.label?'+':'-')+r.id).join(' '));
 if(direct35())names.push('comment physical_gaussians '+graph29().n,'comment graph_sha256 '+graph29().graphSha);
 if(knownCloud())names.push('comment '+version29()+' '+teacher()+' '+(variant28()&&use28?variant28():'first-arrival')+' prompts '+prompts28.points().map(p=>(p.label?'+':'-')+p.id).join(' '));
 if(result?.hierarchy)names.push('comment level '+result.hierarchy.requested+' last_positive '+result.hierarchy.selected);
 const header=['ply','format binary_little_endian 1.0','comment GSN '+scene()+' '+teacher()+' '+(sem?'selected class':'pulse instance'),...names,...(sem&&knownCloud()&&!labels?['comment '+(use28?'optional independent ':'')+'W14 realtime MLP '+Heads18[scene()+'-'+teacher()].weights]:[]),'element vertex '+n,'property float x','property float y','property float z','property uchar red','property uchar green','property uchar blue','property uint gaussian_id',...(sem?['property uchar semantic_class','property uchar original_red','property uchar original_green','property uchar original_blue']:[]),'end_header',''].join('\n');
 const out=new DataView(new ArrayBuffer(stride*n));
 for(let i=0;i<n;i++){
  const id=viewResult32().ids[i],c=sem?colors[semanticClass]:0;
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
 function text(s,x,y,size,c='#eef8fb',width=894){
  // Each title stays inside the same 894 px column as its image. Footer rows span both images.
  const family='px system-ui,"Noto Sans CJK SC",sans-serif';
  let inset;
  for(;;){
   g.font='550 '+size+family;
   const m=g.measureText(s);
   inset=Math.max(0,m.actualBoundingBoxLeft||0);
   const ink=inset+Math.max(m.width,m.actualBoundingBoxRight||0);
   if(ink<=width-2||size<=1)break;
   size=Math.max(1,Math.floor((width-2)*size/ink));
  }
  g.fillStyle=c;g.fillText(s,x+inset,y,width-inset)
 }
 function tile(c,left){
  const z=Math.min(894/c.width,650/c.height);
  g.fillStyle='#192f39';g.fillRect(left,157,894,650);
  g.drawImage(c,left+(894-c.width*z)/2,157+(650-c.height*z)/2,c.width*z,c.height*z)
 }
 g.fillStyle='#0b2026';g.fillRect(0,0,1920,1020);
 text(('GSN  '+version29())+'     /     '+scene()+'     /     '+$('teacher').selectedOptions[0].text,48,64,35,mint);
 text(semantic()?'选区类别 · '+classes[semanticClass].zh:result?.hierarchy?'末个正点 · '+level33(result.hierarchy):$('method').selectedOptions[0].text,978,64,28);
 text((virtual31()?'标定渲染 ':'参考相机 ')+view()+'　·　'+($('overlay').checked?'叠加选区':virtual31()?'三维渲染':'原图'),48,129,24,sub);
 text('三维视角'+(display29?.intrinsic32?' · 标定相机':source29?.visible?' · 原色':'')+'　·　'+$('wave-count').textContent+'　·　'+format(count())+' 个高斯',978,129,24,sub);
 tile(pic,48);tile(cloud,978);
 text('实例解码 '+$('ms').textContent+'　　'+$('seed').textContent,48,889,33,undefined,1824);
 text('传播 '+$('pulseMs').textContent+'　·　'+$('rate').textContent+'　·　'+(knownCloud()?$('semMs').textContent+'　·　':'')+'SH '+(shOn?(model?.colorDegree??3):0)+'　/　耗时不含资源载入与绘制',48,953,23,sub,1824);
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
 stopOptical29();reset12();
 const {mode,cam,groups}=data;
 if(!online)online={teachers:[...$('teacher').options],teacher:teacher(),classes,colors};
 document.body.classList.add('local');
 $('scene').querySelector('[value="local"]')?.remove();
 $('scene').add(new Option(file.name,'local'));$('scene').value='local';
 $('teacher').replaceChildren(new Option(choices[mode][0],mode));
 use28=false;carry29=null;stopNamer29();prompts28.start();
 $('method').replaceChildren(new Option(choices[mode][0],mode));
 $('description').textContent=choices[mode][1];
 $('view').replaceChildren(new Option('本地',1));
 follow31='';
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
 frameSensor32();model=data.model;order=new Uint32Array(model.xyz.length/3);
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

const prompts28=initPrompts29({level33,$,scene,teacher,variant:variant28,dispatch:dispatch29,display:()=>display29,appearance:()=>source29?{color:source29.visible?'native':'pending',nativeColorSha:source29.visible?source29.m.colorSha:null,degree:shOn?3:0}:null,active:knownCloud,remote:()=>use28,modelReady:()=>loaded,save:download,ms:ms10,
 empty(){
  if(!knownCloud())return;
  busy=false;point12=queued=carry29=null;
  if(isolated){isolated=false;pose()}
  clear();$('example').value='custom';if(loaded)ready()
 },
 setWaiting(shot,replay){
  stop();busy=true;enable();
  ++sequence18;pending18=false;
  flight18={shot,replay,pick:performance.now()-shot,send:performance.now(),key:scene()+'-'+teacher()};
  status(version29()+' · 正在传播','wait')
 },
 onDone(data,point,shot){
  stop();selected=point;clickAt=shot;
  resetReadout();
  if(!use28){answer(data);return}
  busy=false;
  if($('name18').checked&&flight18)data.clock18={...flight18,arrived:performance.now()};
  flight18=null;
  const a=prompts28.points(),p=a.filter(r=>r.label).length;
  $('seed').textContent=(a.length===1?'种子':'正点 '+p+' · 负点 '+(a.length-p)+' · 末个正点')+' #'+data.seed+(data.hierarchy?' · '+level33(data.hierarchy):'');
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
 function group(title,keys){
  const row=document.createElement('optgroup');row.label=title;
  row.append(...keys.map(sc=>{const p=GSN29.packs[sc];return new Option(p?prefix29(p)+' / '+p.source:sc,sc)}));
  return row
 }
 $('scene').replaceChildren(group('原八景 · 定版对照',names.filter(sc=>!GSN29.packs[sc])),
   ...Object.entries(GSN29.groups).map(([k,sc])=>group(k+' · 独立建场',sc)));
 $('scene').value=names.includes(params.get('scene'))?params.get('scene'):'scan97';
 $('scene').disabled=false;$('import').disabled=false;
 if([...$('teacher').options].some(c=>c.value===params.get('teacher')))$('teacher').value=params.get('teacher');else $('teacher').value='sam2';
 $('multiHit').checked=params.get('pick')==='ray';
 const requested=(params.get('decoder')||params.get('mode')||'').toLowerCase();
 const decoder=requested==='free33'?'v33':requested==='free32c'?'v32c':requested==='free32b'?'v32b':requested==='free32'?'v32':requested==='free31'?'v31':requested==='free30'?'free':requested;
 $('decoder28').value='w14';
 if(Object.hasOwn(Plans30.modes,decoder)){
  follow31=extra29()||teacher()==='sam2'?retained31(decoder):'';
  if(extra29()){if(!follow31)extChoice30=decoder}
  else if(!Plans30.get(decoder).graph)$('decoder28').value=decoder
 }
 changeScene(true)
})().catch(fail);
initSurface14({$,scene,teacher,cloud,clamp,status,current:()=>({model:source29?.visible?{...model,sh:source29.sh}:model,result,idbuf,selected})})
})();

