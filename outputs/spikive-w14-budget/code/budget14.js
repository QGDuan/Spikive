'use strict';
// An identical 48-value receiver for every row of the comparison.
// Model identity is carried by signed parameters, never by solver branches.
const Budget14=(()=>{
 const versions=Object.freeze(['v0.0','v0.1','v0.2','v0.3']);
 const tags=Object.freeze({'v0.0':0,'v0.1':1,'v0.2':3,'v0.3':6});
 const rounds=['matched'];
 function resolve(d,v,r,b){
   if(!versions.includes(v)||!rounds.includes(r)||!['w14','clean'].includes(b))throw Error('未知版本、训练步数或建图方式');
   const param=d.rounds[r]?.[v],graph=d.graphs[b];
   if(!param||!graph||!param.bindings[b])throw Error('未登记的权重或对照条件');
   const {rounds:available,graphs,...header}=d;
   const sha=param.bindings[b],packed=graph.packed+param.packed+(d.shared?.packed||0);
   return {...header,mode:'budget',version:v,round:r,basis:b,sha,graphSha:sha,param,graph,packed,
      ordinal:tags[v],epoch:roundsIndex(r),fit:d.steps}
 }
 function roundsIndex(r){return rounds.indexOf(r)}
 return {versions,rounds,resolve}
})();
if(typeof module!=='undefined')module.exports=Budget14;
