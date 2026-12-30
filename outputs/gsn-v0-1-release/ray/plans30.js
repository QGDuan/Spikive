'use strict';
// One family of physical rows. All three releases execute in a browser worker.
const Plans30=(()=>{
 const modes=Object.freeze({
  'v0.0':{id:'V0.0',name:'V0.0',supervised:true},
  'v0.1':{id:'V0.1',name:'V0.1',joint:true,supervised:false},
  'v0.1-m':{id:'V0.1-M',name:'V0.1-M',joint:true,supervised:true}
 });
 const key=()=>document.getElementById('teacher').value==='sam2'&&document.getElementById('scene').value!=='local'
   ?document.getElementById('decoder28').value:'v0.0';
 const now=()=>modes[key()];
 const surface=sc=>GSN29.surfaces[sc];
 function graph(sc){
   if(!now().joint)return GSN29.w14[sc];
   const p=typeof Joint01!=='undefined'&&Joint01[key()]?.[sc];
   const f=surface(sc)||BOOT.packs[sc+'-sam2'];
   if(!p||!f||p.mode!=='joint01'||p.scene!==sc||p.version!==key()||p.n!==f.n||p.sha!==p.graphSha||
       (surface(sc)&&(p.xyzSha!==f.xyzSha||p.geometrySha!==f.geometrySha))||
       !/^[a-f0-9]{64}$/.test(p.sha))throw Error(now().name+' 当前场景权重缺失或不匹配');
   return p
 }
 return {modes,key,now,surface,graph}
})();
