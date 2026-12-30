'use strict';
// Every decoder consumes the same physical row in the selected reconstruction.
(function(root){
 function point(m,row,source){
  if(!Number.isInteger(row)||(row<0&&!(row===-1&&source?.ray31))||row>=m.n)throw Error('表面行号无效');
  return {...source,ray:'surface',surface32:{row,direct:true,geometrySha:m.geometrySha,xyzSha:m.xyzSha}}
 }
 function rebind(stack,m){
  if(!m?.w14Mode)return stack;
  return stack.map(rows=>rows.map(r=>{
   const hit=r.point?.surface32;
   if(!hit||hit.xyzSha!==m.xyzSha||r.id!==hit.row)throw Error('提示点与当前重建不匹配');
   return {id:hit.row,label:r.label,point:point(m,hit.row,r.point)}
  }))
 }
 // Per-neuron propagation deduplicates colliding prompts; per-row constraints
 // are kept separately. Never turn the last positive into an empty request.
 function effective(rows){
  if(rows.length<2)return rows;
  const map=new Map();let lastPositive;
  for(const r of rows){
   map.delete(r.id);map.set(r.id,r);
   if(r.label)lastPositive=r
  }
  if(!lastPositive)throw Error('请保留至少一个正点');
  if(!Array.from(map.values()).some(r=>r.label))map.set(lastPositive.id,lastPositive);
  return Array.from(map.values())
 }
 function inspect(model,result,selected){
  return result?.seed??-1
 }
 root.Lineage32={point,rebind,effective,inspect};
 if(typeof module!=='undefined'&&module.exports)module.exports=root.Lineage32
})(globalThis);
