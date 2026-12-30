'use strict';
// Version, appearance, protocol and scene checks are coupled in one plan.
const Plans30=(()=>{
 const modes={
   w14:{id:'W14',release:14,name:'W14'},
   v30stable:{id:'Stable',release:30,name:'V30 · 均衡',graph:'v30stable'},
   free:{id:'V30',release:30,name:'V30 · 无掩码',api:true},
   v33:{id:'V33',release:33,name:'V33 · 层级停止',api:true},
   v32c:{id:'V32C',release:32,name:'V32C · 响应广度',api:true},
   v32b:{id:'V32B',release:32,name:'V32B · 边界校正',api:true},
   v32:{id:'V32',release:32,name:'V32 · 跨视角联合学习',api:true},
   v31:{id:'V31',release:31,name:'V31 · 无掩码',api:true},
   v31r:{id:'V31R',release:31,name:'V31R · 单脉冲校正',api:true},
   v31c:{id:'V31C',release:31,name:'V31C · 条件基线',api:true},
   instant:{id:'Instant',release:31,name:'V31 · 仅同拍',api:true},
   short:{id:'Short',release:31,name:'V31 · 仅近邻',api:true}
 };
 const get=key=>modes[key]||modes.w14;
 function key(){
  const $=id=>document.getElementById(id);
  return $('teacher').value==='sam2'&&$('scene').value!=='local'?$('decoder28').value:'w14'
 }
 const now=()=>get(key());
 const usesRay=()=>now().release===31||now().release===32||now().release===33;
 const reference=()=>usesRay()?'V'+now().release:'V30Observed';
 const endpoint=()=>'/api/free'+now().release+'/';
 const graph=sc=>now().api?null:now().graph?GSN29.variants30[now().graph]?.[sc]:GSN29.w14[sc];
 const surface=sc=>usesRay()?(Optics31[sc]||GSN29.surfaces[sc]):GSN29.surfaces[sc];
 const meta=sc=>surface(sc)||BOOT.packs[sc+'-sam2'];
 const valid=(x,sc)=>x?.scene===sc&&x.reference===reference()&&x.mode===now().id&&
    (key()==='v31r'?x.calibration==='ContrastCharge':key()==='v31c'?x.calibration==='Conditional':!x.calibration)&&
    (!usesRay()||!!meta(sc)?.plySha&&x.optics_sha===meta(sc).plySha)&&
    x.release===now().release&&x.model==='SAM2 '+now().id&&x.n===meta(sc)?.n&&
    x.xyz_sha===GSN29.free30[sc]?.xyz&&x.token_sha===GSN29.free30[sc]?.token;
 return {modes,get,now,key,graph,surface,meta,valid,usesRay,endpoint}
})();
