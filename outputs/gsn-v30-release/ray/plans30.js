'use strict';
// Keep a single decoder identifier across display, worker, API and the exported record.
const Plans30=(()=>{
 const modes={
   w14:{id:'W14',release:14,name:'W14'},
   v30stable:{id:'Stable',release:30,name:'V30 · 均衡',graph:'v30stable'},
   v30:{id:'Adapt',release:30,name:'V30 · 强响应＋扩距',graph:'v30'},
   v30base:{id:'Control',release:30,name:'V30 · 强响应',graph:'v30base'},
   free:{id:'V30',release:30,name:'V30 · 无掩码',api:true},
   instant:{id:'Instant',release:30,name:'V30 · 仅同拍',api:true},
   short:{id:'Short',release:30,name:'V30 · 仅近邻',api:true}
 };
 const get=key=>modes[key]||modes.w14;
 function key(){
  const $=id=>document.getElementById(id);
  return $('teacher').value==='sam2'&&$('scene').value!=='local'?$('decoder28').value:'w14'
 }
 const now=()=>get(key());
 const graph=sc=>now().api?null:now().graph?GSN29.variants30[now().graph]?.[sc]:GSN29.w14[sc];
 const meta=sc=>GSN29.surfaces[sc]||BOOT.packs[sc+'-sam2'];
 const valid=(x,sc)=>x?.scene===sc&&x.reference==='V30Observed'&&x.mode===now().id&&x.release===30&&x.model==='SAM2 '+now().id&&
    x.n===meta(sc)?.n&&x.xyz_sha===GSN29.free30[sc]?.xyz&&x.token_sha===GSN29.free30[sc]?.token;
 return {modes,get,now,key,graph,meta,valid}
})();
