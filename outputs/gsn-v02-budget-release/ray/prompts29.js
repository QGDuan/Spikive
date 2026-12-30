'use strict';
// Input consists only of signed physical Gaussian IDs. Never transfer a selection across versions.
function initPrompts29({$,scene,variant,teacher,dispatch,display,appearance,active,modelReady,setWaiting,onDone,onError,empty,save,ms}){
 const keys=[...$('prompts28').querySelectorAll('[data-label]')],state=$('warm28');
 const limit=32;
 const heading=()=>Plans30.now().name;
 function ready(){state.textContent=heading()+' 已就绪'}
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

 let current='single',stack=[],committed=[],markers,record,request,pack,failed;
 function issue(message,action){
  const el=$('issue28');el.hidden=!message;
  el.firstElementChild.textContent=message||'';
  failed=action
 }
 $('retry28').onclick=()=>{if(failed&&active())failed()};
 const sourceRows=()=>stack.at(-1)||[];
 // Editing always preserves the original camera and the physical row of each point.
 const points=()=>stack===committed&&record?record.rows:sourceRows();
 const labels=rows=>rows.map(({id,label})=>({id,label}));
 const key=r=>r.point?.surface32?.row??r.id;
 function choice(e){return e.altKey?'exclude':e.ctrlKey||e.metaKey?'add':current}
 function update(){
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
 function cancel(){
  reset();pack=markers=null
 }
 function reset(){
  request?.abort();request=null;record=null;current='single';stack=committed=[];
  $('run28').hidden=true;issue();update()
 }
 function start(){
  cancel();
  const enabled=active();
  for(const id of ['prompts28','info28','record28','help28','engine28'])$(id).hidden=!enabled;
  $('exportModel').hidden=!enabled||!!GSN29.packs[scene()];
  document.body.classList.toggle('scale28',enabled);
  document.body.dataset.decoder=scene()==='local'?'local':Plans30.key();
  $('gesture').textContent=enabled?'拖动旋转 · 滚轮沿射线推拉 · Ctrl 补选 · Alt 排除':'点击选取 · 拖动旋转 · 滚轮或双指推拉相机';
  if(!enabled)return;
  const sc=scene();
  pack=Plans30.graph(sc)||BOOT.packs[sc+'-'+teacher()];markers=new Uint8Array(pack.n);
  state.title='';state.textContent='正在载入 '+heading();
 }
 async function send(next,shot,replay=false){
  request?.abort();
  const c=request=new AbortController(),rows=next.at(-1);
  stack=next;issue();update();setWaiting(shot,replay);
  try{
   const inputs=Lineage32.effective(rows),key=Plans30.key(),mode=variant();
   const prompts=labels(inputs);
   const data=await dispatch(prompts,c.signal);
   if(request!==c||!active()||key!==Plans30.key())return;
   const arrived=performance.now(),chosen=inputs,out=data;
   const positives=inputs.filter(p=>p.label);
   if(!out.ids?.length||out.teacher!==teacher()||out.seed!==positives.at(-1).id||
     out.waves[0]!==positives.length||out.waves.at(-1)!==out.ids.length||out.ids.length>pack.n||
     !out.synapse||out.synapse.origin!==out.seed)throw Error('返回的选区与提示点不一致');
   if(GSN29.packs[scene()]&&(data.n!==pack.n||data.networkSha!==pack.sha||data.graphSha!==pack.graphSha||data.featureSha!==pack.featureSha))
     throw Error('突触或冻结特征与当前版本不符');
   out.synapse.mode=mode;
   committed=stack;
   const geometry=display()?.geometrySha||pack.geometrySha||BOOT.packs[scene()+'-gs']?.sha;
   const weights=GSN29.packs[scene()]||Plans30.now().joint?pack.sha:BOOT.packs[scene()+'-'+teacher()+'-syn'].sha;
   record={replay,release:mode,decoder:key,...(Plans30.now().budget?{training:Plans30.training(scene())}:{}),mode,teacher:teacher(),scene:scene(),weightsSha:weights,featureSha:pack.featureSha,
     prompts,geometrySha:geometry,scoringGeometrySha:geometry,time:new Date().toISOString(),rows:chosen,result:data,elapsed_ms:arrived-shot};
   ready();$('run28').hidden=false;
   const text=$('end28').previousElementSibling;
   text.textContent=replay?'切换到结果':'点击到结果';
   text.title=replay?'从切换版本到返回选区，含加载和重新传播':'从点击到解码结果返回，含拾取、线程通信及等待时间';
   $('end28').textContent=ms(arrived-shot);
   $('length28').textContent=String(data.merge?.removed||0)+' 点';
   onDone(out,chosen.find(p=>p.id===out.seed).point,shot);
   request=null;update()
  }catch(error){
   if(request!==c)return;
   request=null;stack=committed;update();
   const message=error.name==='AbortError'?'本机响应超时，请重试':error.message;
   state.textContent='等待重试';
   issue(message,()=>send(next,performance.now(),replay));
   onError(message)
  }
 }
 function input(id,point,mode,shot){
  if(!Number.isInteger(id)||id<0||id>=pack.n){onError('点号无效，请点击可见表面',!!request);return}
  const prior=sourceRows(),label=+(mode!=='exclude');
  const rows=mode==='single'?[]:prior.filter(row=>key(row)!==key({id,point}));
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
 $('record28').onclick=async()=>{
  if(!record||request)return;
  const r=record;
  const optics=appearance(),geometry=display()?.geometrySha||r.geometrySha;
  const bound=pack,ids=Uint32Array.from(r.result.ids);
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',ids)),x=>x.toString(16).padStart(2,'0')).join('');
  const {clock18,live18,pooled,...result}=r.result;
  if(pooled)result.pooled={...pooled,mean:Array.from(pooled.mean)};
  const row={...r,exportGeometrySha:geometry,result:{...result,ids:Array.from(ids),sha}};
  if(GSN29.packs[r.scene])row.physical35={n:bound.n,geometrySha:geometry,graphSha:bound.graphSha,featureSha:bound.featureSha,mode:bound.mode};
  if(optics)row.exportAppearance=optics;
  save(new Blob([JSON.stringify(row)],{type:'application/json'}),'json',r.scene+'-'+r.teacher+'-'+r.mode+'-'+(r.propagation?r.propagation+'-':'')+r.result.synapse.origin+'.json')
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
    if(!n&&!source)continue;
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
 function history(){return (sourceRows().some(r=>r.id<0)?committed:stack).slice()}
 function restore(rows,t0){if(rows.length&&active()){committed=rows;send(rows,t0,true)}}
 return {input,choice,reset,start,cancel,draw,points,ready,history,restore}
}
