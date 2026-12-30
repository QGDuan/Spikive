'use strict';
// Only initiated by a user gesture. Cache the selected content-addressed
// Gaussian bundles. Reference photographs remain on demand.
(()=>{
 const $=id=>document.getElementById(id),open=$('storage12'),panel=$('preload12'),label=$('storageNote12'),one=$('local12'),all=$('all12'),cancel=$('cancel12'),meter=$('meter12');
 const mb=n=>(n/1e6).toFixed(1)+' MB';
 let active;
 const list=scene=>{
   const packs=Object.entries(BOOT.packs).filter(([k,m])=>m.parts&&(!scene||k.startsWith(scene+'-'))).map(([,m])=>m);
   for(const [items,dir]of [[GSN29.surfaces,'data33/'],[GSN29.w14,'w14d/'],[GSN29.colors,'color29/']])
    for(const [sc,m]of Object.entries(items||{}))if(!scene||sc===scene){
      if(m.shared)packs.push({...m.shared,dir});
      packs.push({...m,packed:m.packedNet??m.packed,dir});
      if(m.edges)packs.push({...m.edges,dir})
    }
   for(const [sc,d] of Object.entries(BudgetModels))if(!scene||scene===sc){
     if(d.shared)packs.push({...d.shared,dir:'joint01/'});
     for(const m of [...Object.values(d.graphs),...Object.values(d.rounds).flatMap(x=>Object.values(x))])packs.push({...m,dir:'joint01/'})
   }
   return [...new Map(packs.map(x=>[(x.dir||'data10/')+x.sha,x])).values()]
 };
 const size=ms=>ms.reduce((s,m)=>s+m.packed,0);
 function update(){
   const sc=$('scene').value;
   one.textContent='当前场景 · '+mb(size(list(sc)));
   all.textContent='全部 '+Object.keys(BOOT.catalog).length+' 景 · '+mb(size(list()));
   one.disabled=all.disabled=!!active;cancel.hidden=meter.hidden=!active;
   open.textContent=active?'缓存 '+Math.round(meter.value/meter.max*100)+'%':'缓存场景'
 }
 open.onclick=()=>{
  panel.hidden=!panel.hidden;open.setAttribute('aria-expanded',String(!panel.hidden));update()
 };
 $('scene').addEventListener('change',update);
 one.onclick=()=>cache($('scene').value);all.onclick=()=>cache('');
 cancel.onclick=()=>active?.abort();
 async function cache(sc){
  if(active)return;
  const controller=active=new AbortController(),signal=controller.signal;
  const packs=list(sc),total=size(packs);
  let done=0,added=0;
  const progress=()=>{meter.value=done;update();label.textContent='已校验 '+mb(done)+' / '+mb(total)+'，新增下载 '+mb(added)};
  meter.max=total;progress();
  try{
   const store=await storage12();
   if(!store||!globalThis.crypto?.subtle)throw Error('当前浏览器无法持久缓存');
   for(const m of packs){
    while($('state').dataset.kind==='wait'&&!signal.aborted)await new Promise(r=>setTimeout(r,180));
    signal.throwIfAborted();
    const urls=m.parts.map(p=>new URL((m.dir||'data10/')+p,location.href).href);
    for(let retry=0;retry<2;retry++){
     const fresh=[],entries=[];
     for(const url of urls){
      let resp=!retry&&await store.match(url);
      if(!resp){resp=await fetch(url,{signal,priority:'low',cache:retry?'reload':'default'});fresh.push(url)}
      if(!resp.ok)throw Error('数据下载失败 '+resp.status);
      entries.push(await resp.arrayBuffer());
      if(fresh.includes(url))added+=entries.at(-1).byteLength
     }
     const data=entries.length===1?entries[0]:await new Blob(entries).arrayBuffer();
     const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),b=>b.toString(16).padStart(2,'0')).join('');
     signal.throwIfAborted();
     if(digest!==m.sha||data.byteLength!==m.packed){
      for(const url of urls)await store.delete(url);
      if(retry)throw Error('文件校验失败');
      continue
     }
     for(const url of fresh)await store.put(url,new Response(entries[urls.indexOf(url)]));
     done+=m.packed;progress();break
    }
   }
   label.textContent=(sc||'全部场景')+' · 场景数据已缓存。新增下载 '+mb(added)
  }catch(e){
   label.textContent=signal.aborted?'已取消。再次开始会复用已缓存的数据。':e.name==='QuotaExceededError'?'浏览器可用空间不足。已完成的场景仍可用。':e.message
  }finally{active=null;update()}
 }
})();
