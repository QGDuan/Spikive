'use strict';
const Plans30=(()=>{
 const $=id=>document.getElementById(id);
 const modes=Object.fromEntries(Budget14.versions.map(v=>[v,{
   id:v.toUpperCase(),name:v.toUpperCase(),budget:true,joint:true,
   fixed:v==='v0.0',attention:v==='v0.3',mlp:v==='v0.2'||v==='v0.3'
 }]));
 const enabled=()=>$('teacher').value==='sam2'&&$('scene').value!=='local';
 const key=()=>enabled()?$('decoder28').value:'v0.0';
 const now=()=>enabled()?modes[key()]:{id:'V0.0',name:'V0.0'};
 const surface=sc=>GSN29.surfaces[sc];
 const round=()=>'matched';
 const basis=()=>$('basis02').value;
 function graph(sc,request=key()){
   if(!enabled())return GSN29.w14[sc];
   const p=Budget14.resolve(BudgetModels[sc],request,round(),basis());
   const f=surface(sc)||BOOT.packs[sc+'-sam2'];
   if(!p||!f||p.version!==request||p.scene!==sc||p.n!==f.n||p.sha!==p.graphSha||
      (surface(sc)&&(p.xyzSha!==f.xyzSha||p.geometrySha!==f.geometrySha))||
      !/^[a-f0-9]{64}$/.test(p.sha))throw Error('所选权重与本场景不匹配');
   return p
 }
 function training(sc){
    const p=graph(sc);
    return {round:p.round,basis:p.basis,steps:p.fit,terminalSteps:p.terminal,
      initialGraph:p.graph.sha,signature:p.param.sha,maskLoss:false,maskGraph:p.basis==='w14',
      baseline:p.version==='v0.0'&&p.basis==='w14'&&p.round==='matched',
      mlp:now().mlp,frozenSynapses:now().fixed,attention:now().attention}
 }
 function restore(sc,name,signed){
   const next={'v0.0-wb':'v0.1','v0.1':'v0.2','v0.2':'v0.3'}[name];
   const prior=BudgetModels[sc]?.rounds[round()]?.[next]?.previous?.[basis()];
   if(signed&&prior===signed)return next;
   return Object.hasOwn(modes,name)?name:'v0.0'
 }
 function historical(row){return row}
 return {modes,key,now,graph,surface,historical,restore,training,basis,round}
})();
