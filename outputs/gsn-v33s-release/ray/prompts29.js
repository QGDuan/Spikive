'use strict';
// Dispatch to the W14 worker or the selected local API using the full
// set of current 3D prompt IDs, never a previous segmentation or a photo.
function initPrompts29({level33,$,scene,variant,teacher,remote,dispatch,display,appearance,active,modelReady,setWaiting,onDone,onError,empty,save,ms}){
 const keys=[...$('prompts28').querySelectorAll('[data-label]')],state=$('warm28');
 const limit=32;
 const layers=$('layers33'),buttons=Array.from(layers.querySelectorAll('[data-level]'));
 const levelParam=new URLSearchParams(location.search).get('level');
 let level=levelParam==='score'||levelParam==='part'||levelParam==='middle'||levelParam==='whole'?levelParam:'auto';
 // Layer changes reuse the original signed rays. The classification, old
 // membership and corrected selection never go back to the decoder.
 for(const b of buttons)b.onclick=()=>{
   if(variant()!=='V33'||!active()||b.dataset.level===level)return;
   level=b.dataset.level;
   if(stack.length)send(stack,performance.now(),true);
   else drawLayers()
 };
 function drawLayers(){
   layers.hidden=!active()||variant()!=='V33';
   const h=layers.hidden||request?null:record?.result.hierarchy;
   layers.setAttribute('aria-busy',String(!layers.hidden&&!!request));
   for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.level===level));
   const f=n=>n.toLocaleString('en-US');
   $('layerChoice33').textContent=h?'末个正点 · '+level33(h):layers.hidden?'':request?'正在传播…':'点选后可切换';
   const scored=h?.requested==='score';
   $('scores33').hidden=!scored;
   const decimal=v=>(v>0?'+':'')+(v&&Math.abs(v)<.000005?v.toExponential(2):v.toFixed(5));
   for(const [k,name] of ['part','middle','whole'].entries()){
     const score=$('score33'+name);
     score.textContent=scored?decimal(h.scores[k]):'';
     score.title=scored?'相对评分 '+h.scores[k]:'';
     $('range33'+name).textContent=h?f(h[name])+' 点\n末拍 '+h[name+'_tick']:'';
   }
   const detail=$('layerDetail33');detail.hidden=!h;
   if(h){
     const waves=record.result.waves,last=waves.length-1;
     $('layerEnd33').textContent='选区末拍 '+last+' · 新增 '+f(waves[last]-(waves[last-1]||0))+' 点';
     $('layerMargin33').textContent=scored?'整体评分与其余最高分之差 '+decimal(h.margin)+'。各正负点独立选择最高分。按钮显示末个正点的范围、末拍与评分，选区末拍按合并结果统计。':'整体证据 '+(h.margin>0?'+':'')+(h.margin&&Math.abs(h.margin)<.0005?h.margin.toExponential(2):h.margin.toFixed(3))+'。非负时自动选整体，负值时再比较中层与部件。自动模式逐点判断，手动模式作用于所有点。三层范围与末拍只统计末个正点。选区末拍统计所有提示合并后的结果。'
   }else{
     detail.open=false;$('layerEnd33').textContent=$('layerMargin33').textContent=''
   }
 }
 function checkLayers(h,n){
   if(level==='score'&&(!Array.isArray(h?.scores)||h.scores.length!==3||!h.scores.every(Number.isFinite)||
     h.selected!==h.automatic||!['part','middle','whole'].includes(h.selected)||
     h.scores[['part','middle','whole'].indexOf(h.selected)]<Math.max(...h.scores)-1e-6))
     throw Error('候选评分与所选层级不符，请重试');
  if(!h||h.requested!==level||!['part','middle','whole'].includes(h.selected)||
      (!['auto','score'].includes(level)&&level!==h.selected)||!Number.isFinite(h.margin)||
      ![h.part,h.middle,h.whole,h.part_tick,h.middle_tick,h.whole_tick].every(v=>Number.isSafeInteger(v)&&v>=0)||
      h.part>n||h.middle>n||h.whole>n)throw Error('层级与本次请求不符，请重试')
 }
 const release=()=>Plans30.now().release;
 const heading=()=>Plans30.now().name;
 function ready(){state.textContent=heading()+' 已就绪'}
 function coverage(data){
   const panel=$('consensus32'),summary=$('scope32'),a=data?.consensus;
   const unit=x=>Number.isFinite(x)&&x>=0&&x<=1;
   const valid=(data?.mode==='V32'||data?.mode==='V32B'||data?.mode==='V32C'||data?.mode==='V33')&&Number.isInteger(a?.seed_views)&&a.seed_views>=0&&unit(a.repeated)&&unit(a.active_repeated);
   panel.hidden=!valid;
   if(!valid){panel.open=false;summary.textContent='';return}
   const percent=x=>(x*100).toFixed(1)+'%';
   summary.textContent=a.seed_views+' 视角 · 共见　接收 '+percent(a.repeated)+' / 发放 '+percent(a.active_repeated)
 }
 function scaleCode(){
  const el=$('metric29');
  el.textContent=remote()?'非空拍数':'冲突排除';
  el.title=remote()?'含初始正点的非空发放批次数':'W14 多点时，排除早于正点或同拍到达的高斯'
 }
 function edit(i,op){
  const prior=sourceRows(),row=prior[i];if(!row)return;
  const rows=prior.slice();
  if(op==='remove')rows.splice(i,1);else rows[i]={...row,label:1-row.label};
  if(!rows.length){empty();return}
  if(!rows.some(r=>r.label)){onError('请保留至少一个正点',!!request);return}
  send([...stack.slice(-63),rows],performance.now())
 }
 function list(rows){
  $('list29').hidden=!rows.length;
  $('count29').textContent=rows.length+' 个提示点';
  $('rows29').replaceChildren(...rows.map((r,i)=>{
   const item=document.createElement('div'),tag=document.createElement('span'),flip=document.createElement('button'),del=document.createElement('button');
   tag.textContent=(r.label?'＋':'−')+(r.rawId!=null&&r.rawId!==r.id?' #'+r.rawId+' →':'')+' #'+r.id+' · '+(r.point?.view==null?'三维':'相机 '+r.point.view)
     +(r.point?.ray==='surface'?' · 表面':'');
   item.dataset.positive=String(r.label);
   flip.textContent=r.label?'改负':'改正';del.textContent='移除';
   const solo=r.label&&!rows.some((x,k)=>x.label&&i!==k);
   flip.disabled=!!solo;del.disabled=!!solo&&rows.length>1;
   flip.setAttribute('aria-label',r.id+' '+flip.textContent);del.setAttribute('aria-label','移除 '+r.id);
   flip.onclick=()=>edit(i,'flip');del.onclick=()=>edit(i,'remove');
   item.append(tag,flip,del);return item
  }))
 }

 let switchFrame=0;
 let current='single',stack=[],committed=[],markers,record,loading,request,pack,valid=true,failed;
 function issue(message,action){
  const el=$('issue28');el.hidden=!message;
  el.firstElementChild.textContent=message||'';
  failed=action
 }
 $('retry28').onclick=()=>{if(failed&&active())failed()};
 const sourceRows=()=>stack.at(-1)||[];
 // Only the displayed rows may contain corrected IDs. History stays in
 // original click coordinates, including the camera of each individual ray.
 const points=()=>stack===committed&&record?record.rows:sourceRows();
 const labels=rows=>rows.map(({id,label})=>({id,label}));
 const key=r=>r.point?.surface32?.row??r.id;
 function choice(e){return e.altKey?'exclude':e.ctrlKey||e.metaKey?'add':current}
 function update(){
  drawLayers();
  const rows=points(),p=rows.reduce((a,r)=>a+r.label,0);
  $('points28').textContent=rows.length?'正点 '+p+'  ·  负点 '+(rows.length-p):'单点或多点 · 最多 '+limit+' 点';
  $('record28').disabled=!record||!!request;
  list(rows);const noInput=!rows.length;
  if(noInput&&current==='exclude')current='add';
  for(const b of keys){
    b.setAttribute('aria-pressed',String(b.dataset.label===current));
    b.disabled=b.dataset.label==='exclude'&&noInput
  }
  $('undo28').disabled=$('clear28').disabled=noInput;
  const size=pack?.n;
  if(size&&markers?.length!==size)markers=new Uint8Array(size);
  if(markers)markers.fill(0);
  for(let i=0;i<rows.length;i++)markers[key(rows[i])]=i+1
 }
 // Warmup overlaps only the renderer. A failed warm request cannot produce
 // a selection. A click always performs its own validated scene lookup.
 async function post(name,body,ctrl){
   const timer=setTimeout(()=>ctrl.abort(),45000);
   try{
    const r=await fetch(Plans30.endpoint()+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:ctrl.signal,cache:'no-store'});
    const data=await r.json().catch(()=>null);
    if(!r.ok||!data||data.error)throw Error(data?.error||'本机服务未就绪 ('+r.status+')');
    return data
   }finally{clearTimeout(timer)}
 }
 function cancel(){
  cancelAnimationFrame(switchFrame);switchFrame=0;
  loading?.abort();loading=null;reset();pack=markers=null
 }
 function reset(){
  request?.abort();request=null;record=null;current='single';stack=committed=[];
  $('run28').hidden=$('unseen28').hidden=$('hit31').hidden=true;coverage();
  if(!loading)issue();
  update()
 }
 function start(){
  cancel();valid=true;
  const enabled=active();
  for(const id of ['prompts28','info28','record28','help28'])$(id).hidden=!enabled;
  $('exportModel').hidden=remote()||!enabled||!!GSN29.packs[scene()];
  $('engine28').hidden=$('teacher').value!=='sam2';
  document.body.classList.toggle('scale28',enabled);
  document.body.dataset.decoder=scene()==='local'?'local':Plans30.key();
  $('gesture').textContent=enabled?'拖动旋转 · 滚轮沿射线推拉 · Ctrl 补选 · Alt 排除':'点击选取 · 拖动旋转 · 滚轮或双指推拉相机';
  if(!enabled)return;
  const sc=scene();
  pack=Plans30.graph(sc)||BOOT.packs[sc+'-'+teacher()];markers=new Uint8Array(pack.n);scaleCode();
  state.title='';state.dataset.load='';
  if(remote())warm(sc);else state.textContent='正在载入 '+heading()
 }
 function warm(sc){
  issue();valid=true;
  const c=loading=new AbortController();
  state.textContent='正在载入 '+heading();state.title='';
  post('warm',{scene:sc,mode:variant()},c).then(data=>{
    if(loading!==c)return;
    if(!Plans30.valid(data,sc)){valid=false;throw Error('版本、场景或点号不匹配')}
    ready();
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
  if(!Plans30.valid(data,scene())||!Array.isArray(ids)||!ids.length||!Array.isArray(waves)||waves[0]!==positive.length||
     waves.at(-1)!==ids.length||waves.some((n,i)=>!Number.isInteger(n)||n<(waves[i-1]||0))||
     data.n!==pack.n||data.scene!==scene()||data.same+data.cross+positive.length!==ids.length||
     data.fired!==ids.length||!Number.isFinite(data.ms))
    throw Error('服务返回的拍次或点号数量不一致');
  if(variant()==='V33')checkLayers(data.hierarchy,pack.n);
  const seen=new Uint8Array(pack.n);
  for(let k=0;k<ids.length;k++){
   const i=ids[k];if(!Number.isInteger(i)||i<0||i>=pack.n||seen[i])throw Error('点号越界或重复');
   seen[i]=k<positive.length?2:1
  }
  if(rows.some(p=>p.label?seen[p.id]!==2:!!seen[p.id]))throw Error('提示点未按约束激活');
  if(!f||f.origin!==positive.at(-1).id||!Array.isArray(f.axes)||![f.strengths,f.weights,f.targets].every(a=>a?.length===f.axes.length))throw Error('突触与提示点不一致');
  const kernel=[],sh=new Array(16).fill(0),directions=[],first=new Set(ids.slice(waves[0],waves[1]??waves[0]));
  for(let k=0;k<f.axes.length;k++){
   const d=f.axes[k],w=f.weights[k],t=f.targets[k],s=f.strengths[k];
   if(!Array.isArray(d)||d.length!==3||!d.every(Number.isFinite)||!Number.isInteger(t)||t<0||t>=pack.n||![s,w].every(Number.isFinite))throw Error('突触记录不完整');
   kernel.push([...d,s]);directions.push(...d);
   const y=Y10(...d);for(let j=0;j<sh.length;j++)sh[j]+=w*y[j]
  }
  const fan={...f,kernel,sh,directions,target:f.targets,active:f.targets.map(i=>+first.has(i)),seeds:f.targets.map(i=>+(seen[i]===2)),free30:true,mode:data.mode};
  return {...data,ids:Uint32Array.from(ids),synapse:fan,seed:f.origin,teacher:'sam2',free30:true}
 }
 async function send(next,shot,replay=false){
  cancelAnimationFrame(switchFrame);switchFrame=0;
  request?.abort();
  const c=request=new AbortController(),rows=next.at(-1);
  stack=next;issue();update();setWaiting(shot,replay);
  try{
   if(!valid)throw Error('场景或点号不匹配');
   const inputs=Lineage32.effective(rows);
   const withRay=Plans30.usesRay();
   const raw=withRay?inputs.map(({id,label,point})=>({id:point.rawId31??id,label,ray:Rays31.validate(point.ray31)})):labels(inputs);
   const body={scene:scene(),mode:Plans30.now().id,prompts:raw};
   if(body.mode==='V33')body.level=level;
   const data=remote()?await post('click',body,c):await dispatch(body.prompts,c.signal);
   if(request!==c||!active())return;
   const arrived=performance.now();
   const chosen=withRay?Rays31.resolve(inputs,data,pack.n):inputs;
   const out=remote()?packet(data,chosen):data;
   if(!remote()&&(!out.ids?.length||out.seed!==inputs.filter(p=>p.label).at(-1).id||out.waves[0]!==inputs.filter(p=>p.label).length||out.waves.at(-1)!==out.ids.length))throw Error('W14 返回与点号不一致');
   if(!remote()&&pack.mode==='physical35'&&(data.n!==pack.n||data.networkSha!==pack.sha||data.graphSha!==pack.graphSha||data.featureSha!==pack.featureSha))
     throw Error('突触或冻结特征与当前方案不符');
   if(withRay&&rows.some(r=>r.id<0)){
    if(rows.length!==chosen.length)throw Error('请分别提交未命中表面的射线');
    // A recovered background ray has no legacy Gaussian. Keep the first
    // physical ID for old decoders, while retaining the original -1 ray.
    const restored=rows.map((r,i)=>r.id>=0?r:{...r,id:chosen[i].id,point:{...chosen[i].point,rawId31:-1}});
    if(new Set(restored.map(r=>r.id)).size!==restored.length)throw Error('该射线已对应现有提示点');
    stack=[...next.slice(0,-1),restored]
   }
   committed=stack;
   record={replay,release:release(),remote30:remote(),decoder:Plans30.key(),teacher:teacher(),...body,prompts:labels(chosen),...(withRay?{raw_prompts:raw,raw_rows:rows}:{}),geometrySha:display()?.geometrySha||pack.geometrySha,scoringGeometrySha:display()?.geometrySha||pack.geometrySha,time:new Date().toISOString(),rows:chosen,result:data,elapsed_ms:arrived-shot};
   ready();
   if(remote()&&(data.load_ms>0||!state.title)){state.title='本机载入 '+ms(data.load_ms);state.dataset.load=String(data.load_ms)}
   $('run28').hidden=false;coverage(data);$('unseen28').hidden=data.observed!==false;
   const text=$('end28').previousElementSibling;
   text.textContent=replay?'切换到结果':'点击到结果';
   text.title=replay?'从切换版本到返回选区，含加载和重新传播':'从点击到解码结果返回，含拾取、本机通信及等待时间';
   $('end28').textContent=ms(arrived-shot);
   $('length28').textContent=!remote()?String(data.merge?.removed||0)+' 点':String(data.waves.filter((v,i)=>v>(data.waves[i-1]||0)).length)+' 拍';
   const hit=$('hit31');
   hit.hidden=!withRay;
   if(withRay){
    const p=chosen.find(r=>r.id===out.seed),changed=chosen.filter(r=>r.rawId!==r.id).length;
    hit.textContent=(p.rawId===-1?'射线恢复 #'+p.id:p.id===p.rawId?'射线命中 #'+p.id:'射线 #'+p.rawId+' → #'+p.id)+(chosen.length>1?' · 校正 '+changed+'/'+chosen.length:'');
    hit.textContent+=' · '+ms(data.ray_ms);
    hit.title='末个正点的实际输入。突触与传播使用校正后的高斯。耗时仅计整组射线求交，不含光学数据准备 '+ms(data.geometry_ms)+'。'
   }
   onDone(out,chosen.find(p=>p.id===out.seed).point,shot);
   request=null;update()
  }catch(error){
   if(request!==c)return;
   const retryLevel=level;
   if(record?.result.hierarchy)level=record.result.hierarchy.requested;
   request=null;stack=committed;update();
   const message=error.name==='AbortError'?'本机响应超时，请重试':error.message;
   state.textContent='等待重试';
   issue(message,()=>{level=retryLevel;if(valid)send(next,performance.now(),replay);else warm(scene())});
   onError(message)
  }
 }
 function input(id,point,mode,shot){
  if(!Number.isInteger(id)||(id<0&&!(Plans30.usesRay()&&id===-1&&point?.ray31))||id>=pack.n){onError('点号无效，请点击可见表面',!!request);return}
  const prior=sourceRows(),label=+(mode!=='exclude');
  const rows=mode==='single'?[]:prior.filter(row=>key(row)!==key({id,point}));
  if(!label&&!rows.some(row=>row.label)){onError('请保留至少一个正点',!!request);return}
  if(id<0&&sourceRows().some(r=>r.id<0)){onError('正在确认上一条射线，请稍后',!!request);return}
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
 $('record28').onclick=async()=>{
  if(!record||request)return;
  const r=record;
  const optics=appearance(),geometry=display()?.geometrySha||r.geometrySha;
  const bound=pack,ids=Uint32Array.from(r.result.ids);
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',ids)),x=>x.toString(16).padStart(2,'0')).join('');
  const {clock18,live18,pooled,...result}=r.result;
  if(pooled)result.pooled={...pooled,mean:Array.from(pooled.mean)};
  const row={...r,exportGeometrySha:geometry,result:{...result,ids:Array.from(ids),sha}};
  if(!r.remote30&&bound.mode==='physical35')row.physical35={n:bound.n,geometrySha:geometry,graphSha:bound.graphSha,featureSha:bound.featureSha,mode:bound.mode};
  if(r.remote30)row['free'+r.release]={n:bound.n,geometrySha:geometry,xyzSha:result.xyz_sha,featureSha:result.token_sha,mode:'physical'+r.release};
  if(optics)row.exportAppearance=optics;
  save(new Blob([JSON.stringify(row)],{type:'application/json'}),'json',r.scene+'-'+r.teacher+'-'+r.mode+'-'+r.result.synapse.origin+'.json')
 };
 document.addEventListener('keydown',e=>{
  if(!active()||!modelReady()||e.defaultPrevented||$('orb14').open||e.target.closest?.('input,select,textarea,[contenteditable]'))return;
  if(e.key==='Escape'){e.preventDefault();empty()}
  else if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'&&!e.shiftKey){e.preventDefault();undo()}
 });
 // Pin a point only when the corresponding Gaussian is actually visible
 // in the new frame. Positive and negative dots do not modify the hit map.
 function draw(ctx,map,w,h,factor,photo,viewport){
  const rows=points();
  if(!markers||!rows.length||map?.length!==w*h)return;
  const centers=rows.map(()=>[0,0,0]);
  const active=display()?.geometrySha;
  for(let p=0;p<map.length;p++){
    const id=map[p];if(id<0||!markers[id])continue;
    const at=markers[id]-1;
    const center=centers[at];
    center[0]+=p%w;center[1]+=Math.floor(p/w);center[2]++
  }
  ctx.save();
  for(let i=0;i<rows.length;i++){
    const [x,y,n]=centers[i],{point,label}=rows[i];
    const source=photo&&point.view===photo.view&&(point.sensorSha==null||point.sensorSha===active);
    const ray=point.ray31,exact=(record?.release===31||record?.release===32||record?.release===33)&&
      (photo?point.view===photo.view&&!point.screen:Rays31.same(viewport,ray));
    if(!n&&!exact)continue;
    const a=(exact?ray.x:source?point.x:x/n)+.5,b=(exact?ray.y:source?point.y:y/n)+.5;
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
 function history(){return (sourceRows().some(r=>r.id<0)?committed:stack).slice()}
 function restore(rows,t0){if(rows.length&&active()){committed=rows;send(rows,t0,true)}}
 function switchVariant(){
  scaleCode();document.body.dataset.decoder=Plans30.key();
  const shot=performance.now();
  cancelAnimationFrame(switchFrame);
  loading?.abort();request?.abort();loading=request=record=null;committed=stack;
  $('run28').hidden=$('unseen28').hidden=$('hit31').hidden=true;coverage();
  valid=true;issue();update();state.textContent='正在载入 '+heading();state.title='';
  // Coalesce same-frame mode changes before the server touches a weight
  // file. A real prompt also warms the model, so never enqueue both jobs.
  switchFrame=requestAnimationFrame(()=>{
   switchFrame=0;
   if(!active())return;
   if(stack.length)send(stack,shot,true);else warm(scene())
  })
 }
 return {input,choice,reset,start,cancel,draw,points,switchVariant,ready,history,restore}
}
