'use strict';
// The server alone decides membership. Every request starts with the full
// set of current 3D prompt IDs, never a previous segmentation or a photo.
function initPrompts28({$,scene,variant,active,modelReady,setWaiting,onDone,onError,empty,save,ms}){
 const keys=[...$('prompts28').querySelectorAll('[data-label]')],state=$('warm28');
 const limit=32;
 let switchFrame=0;
 let current='single',stack=[],committed=[],markers,record,loading,request,pack,valid=true,failed;
 function issue(message,action){
  const el=$('issue28');el.hidden=!message;
  el.firstElementChild.textContent=message||'';
  failed=action
 }
 $('retry28').onclick=()=>{if(failed&&active())failed()};
 const points=()=>stack.at(-1)||[];
 const labels=rows=>rows.map(({id,label})=>({id,label}));
 function choice(e){return e.altKey?'exclude':e.ctrlKey||e.metaKey?'add':current}
 function update(){
  const rows=points(),p=rows.reduce((a,r)=>a+r.label,0);
  $('points28').textContent=rows.length?'正点 '+p+'  ·  负点 '+(rows.length-p):'单点或多点 · 最多 '+limit+' 点';
  $('record28').disabled=!record||!!request;
  const noInput=!rows.length;
  if(noInput&&current==='exclude')current='add';
  for(const b of keys){
    b.setAttribute('aria-pressed',String(b.dataset.label===current));
    b.disabled=b.dataset.label==='exclude'&&noInput
  }
  $('undo28').disabled=$('clear28').disabled=noInput;
  if(markers)markers.fill(0);
  for(let i=0;i<rows.length;i++)markers[rows[i].id]=i+1
 }
 // Warmup overlaps only the renderer. A failed warm request cannot produce
 // a selection. A click always performs its own validated scene lookup.
 async function post(name,body,ctrl){
   const timer=setTimeout(()=>ctrl.abort(),45000);
   try{
    const r=await fetch('/api/v28/'+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:ctrl.signal,cache:'no-store'});
    const data=await r.json().catch(()=>null);
    if(!r.ok||!data||data.error)throw Error(data?.error||'本机 V28 未就绪 ('+r.status+')');
    return data
   }finally{clearTimeout(timer)}
 }
 function cancel(){
  cancelAnimationFrame(switchFrame);switchFrame=0;
  loading?.abort();loading=null;reset();pack=markers=null
 }
 function reset(){
  request?.abort();request=null;record=null;current='single';stack=committed=[];
  $('run28').hidden=$('unseen28').hidden=true;
  if(!loading)issue();
  update()
 }
 function start(){
  cancel();valid=true;
  const enabled=active();
  for(const id of ['prompts28','info28','record28','help28'])$(id).hidden=!enabled;
  $('exportModel').hidden=enabled;
  $('engine28').hidden=$('teacher').value!=='sam2';
  document.body.classList.toggle('scale28',enabled);
  document.body.dataset.decoder=enabled?'v28':scene()==='local'?'local':'w14';
  $('gesture').textContent=enabled?'拖动旋转 · 滚轮缩放 · Ctrl 补选 · Alt 排除':'点击选取 · 拖动旋转 · 滚轮或双指缩放';
  if(!enabled)return;
  const sc=scene();
  pack=BOOT.packs[sc+'-sam2'];markers=new Uint8Array(pack.n);
  warm(sc)
 }
 function warm(sc){
  issue();valid=true;
  const c=loading=new AbortController();
  state.textContent='正在载入 V28';state.title='';
  post('warm',{scene:sc,mode:variant()},c).then(data=>{
    if(loading!==c)return;
    if(data.n!==pack.n||data.scene!==sc||data.release!==28||data.mode!==variant()||data.model!=='SAM2 '+variant()){valid=false;throw Error('版本、场景或点号不匹配')}
    state.textContent='V28 已就绪';
    state.title='本机载入 '+ms(data.load_ms);
    state.dataset.load=String(data.load_ms)
  }).catch(e=>{
    if(loading!==c)return;
    state.textContent=valid?'等待本机响应':'点号不匹配';state.title=e.message
    if(!request&&!record)issue(e.message,()=>warm(sc))
  }).finally(()=>{if(loading===c)loading=null});
 }
 function packet(data,rows){
  const {ids,waves,synapse:f}=data;
  const positive=rows.filter(p=>p.label);
  if(data.release!==28||data.mode!==variant()||data.model!=='SAM2 '+variant()||!Array.isArray(ids)||!ids.length||!Array.isArray(waves)||waves[0]!==positive.length||
     waves.at(-1)!==ids.length||waves.some((n,i)=>!Number.isInteger(n)||n<(waves[i-1]||0))||
     data.n!==pack.n||data.scene!==scene()||data.same+data.cross+positive.length!==ids.length||
     data.fired!==ids.length||!Number.isFinite(data.ms))
    throw Error('V28 返回的拍次或点号数量不一致');
  const seen=new Uint8Array(pack.n);
  for(let k=0;k<ids.length;k++){
   const i=ids[k];if(!Number.isInteger(i)||i<0||i>=pack.n||seen[i])throw Error('V28 点号越界或重复');
   seen[i]=k<positive.length?2:1
  }
  if(rows.some(p=>p.label?seen[p.id]!==2:!!seen[p.id]))throw Error('V28 提示点未按约束激活');
  if(!f||f.origin!==positive.at(-1).id||!Array.isArray(f.axes)||![f.strengths,f.weights,f.targets].every(a=>a?.length===f.axes.length))throw Error('突触与提示点不一致');
  const kernel=[],sh=new Array(16).fill(0),directions=[],first=new Set(ids.slice(waves[0],waves[1]??waves[0]));
  for(let k=0;k<f.axes.length;k++){
   const d=f.axes[k],w=f.weights[k],t=f.targets[k],s=f.strengths[k];
   if(!Array.isArray(d)||d.length!==3||!d.every(Number.isFinite)||!Number.isInteger(t)||t<0||t>=pack.n||![s,w].every(Number.isFinite))throw Error('突触记录不完整');
   kernel.push([...d,s]);directions.push(...d);
   const y=Y10(...d);for(let j=0;j<sh.length;j++)sh[j]+=w*y[j]
  }
  const fan={...f,kernel,sh,directions,target:f.targets,active:f.targets.map(i=>+first.has(i)),seeds:f.targets.map(i=>+(seen[i]===2)),v28:true,mode:data.mode};
  return {...data,ids:Uint32Array.from(ids),synapse:fan,seed:f.origin,teacher:'sam2',v28:true}
 }
 async function send(next,shot){
  cancelAnimationFrame(switchFrame);switchFrame=0;
  request?.abort();
  const c=request=new AbortController(),rows=next.at(-1);
  stack=next;issue();update();setWaiting();
  try{
   if(!valid)throw Error('场景或点号不匹配');
   const body={scene:scene(),mode:variant(),prompts:labels(rows)};
   const data=await post('click',body,c);
   if(request!==c||!active())return;
   const arrived=performance.now(),out=packet(data,rows);
   committed=stack;
   record={release:28,teacher:'sam2',...body,geometrySha:pack.geometrySha,time:new Date().toISOString(),rows,result:data,elapsed_ms:arrived-shot};
   state.textContent='V28 已就绪';
   if(data.load_ms>0||!state.title){state.title='本机载入 '+ms(data.load_ms);state.dataset.load=String(data.load_ms)}
   $('run28').hidden=false;$('unseen28').hidden=data.observed!==false;
   $('end28').textContent=ms(arrived-shot);
   $('length28').textContent=data.observed!==false&&Number.isFinite(data.scale)?Number(data.scale.toPrecision(4)).toString():'—';
   onDone(out,rows.find(p=>p.id===out.seed).point,shot);
   request=null;update()
  }catch(error){
   if(request!==c)return;
   request=null;stack=committed;update();
   const message=error.name==='AbortError'?'本机响应超时，请重试':error.message;
   state.textContent='等待重试';
   issue(message,()=>valid?send(next,performance.now()):warm(scene()));
   onError(message)
  }
 }
 function input(id,point,mode,shot){
  if(!Number.isInteger(id)||id<0||id>=pack.n){onError('点号无效，请点击可见表面',!!request);return}
  const prior=points(),label=+(mode!=='exclude');
  const rows=mode==='single'?[]:prior.filter(row=>row.id!==id);
  if(!label&&!rows.some(row=>row.label)){onError('请保留至少一个正点',!!request);return}
  if(rows.length>=limit){onError('最多 32 点，请先撤销或清空',!!request);return}
  rows.push({id,label,point});
  send([...stack.slice(-63),rows],shot)
 }
 function undo(){
  if(!points().length)return;
  if(stack.length===1){empty();return}
  send(stack.slice(0,-1),performance.now())
 }
 $('undo28').onclick=undo;$('clear28').onclick=()=>empty();
 for(const b of keys)b.onclick=()=>{current=b.dataset.label;update()};
 $('record28').onclick=()=>{if(record&&!request)save(new Blob([JSON.stringify(record)],{type:'application/json'}),'json',scene()+'-v28-'+record.mode+'-'+record.result.synapse.origin+'.json')};
 document.addEventListener('keydown',e=>{
  if(!active()||!modelReady()||e.defaultPrevented||$('orb14').open||e.target.closest?.('input,select,textarea,[contenteditable]'))return;
  if(e.key==='Escape'){e.preventDefault();empty()}
  else if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'&&!e.shiftKey){e.preventDefault();undo()}
 });
 // Pin a point only when the corresponding Gaussian is actually visible
 // in the new frame. Positive and negative dots do not modify the hit map.
 function draw(ctx,map,w,h,factor,photo){
  const rows=points();
  if(!markers||!rows.length||map?.length!==w*h)return;
  const centers=rows.map(()=>[0,0,0]);
  for(let p=0;p<map.length;p++){
    const id=map[p];if(id<0||!markers[id])continue;
    const center=centers[markers[id]-1];
    center[0]+=p%w;center[1]+=Math.floor(p/w);center[2]++
  }
  ctx.save();
  for(let i=0;i<rows.length;i++){
    const [x,y,n]=centers[i];if(!n)continue;
    const {point,label}=rows[i],source=photo&&point.view===photo.view;
    const a=(source?point.x:x/n)+.5,b=(source?point.y:y/n)+.5;
    const u=photo?(a-photo.x)*photo.z:a,v=photo?(b-photo.y)*photo.z:b,r=Math.max(4,7.4*factor);
    ctx.beginPath();ctx.arc(u,v,r,0,2*Math.PI);ctx.fillStyle=label?'#087451':'#c4452a';ctx.fill();
    ctx.lineWidth=r*.22;ctx.strokeStyle='#fbffff';ctx.stroke();ctx.beginPath();
    ctx.moveTo(u-.48*r,v);ctx.lineTo(u+.48*r,v);
    if(label){ctx.moveTo(u,v-.48*r);ctx.lineTo(u,v+.48*r)}
    ctx.stroke()
  }
  ctx.restore()
 }
 // Same geometry, different learned field. A mode transition keeps the
 // prompt history only. It invalidates result IDs and requests immediately.
 function switchVariant(){
  const shot=performance.now();
  cancelAnimationFrame(switchFrame);
  loading?.abort();request?.abort();loading=request=record=null;committed=stack;
  $('run28').hidden=$('unseen28').hidden=true;
  valid=true;issue();update();state.textContent='正在载入 V28';state.title='';
  // Coalesce same-frame mode changes before the server touches a weight
  // file. A real prompt also warms the model, so never enqueue both jobs.
  switchFrame=requestAnimationFrame(()=>{
   switchFrame=0;
   if(!active())return;
   if(stack.length)send(stack,shot);else warm(scene())
  })
 }
 return {input,choice,reset,start,cancel,draw,points,switchVariant}
}
