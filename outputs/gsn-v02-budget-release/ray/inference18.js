// This module knows neither scene names nor seed IDs. Create one runtime per basis.
// Trained parameters may be retained. Never cache a selection or any predicted score.
(function(exports){
 'use strict';
 const H=128,D=1536,Q=33+H;
 function bind(head,projection,limit){
   if(!limit||head.byteLength!==264836||projection.byteLength!==159*D*4)
     throw Error('三维分类头与特征不匹配');
   const U=new Float32Array(head,0,33*H),scale=new Float32Array(head,4*33*H,Q);
   const W=new Int8Array(head,4*(33*H+Q),Q*D),C=new Float32Array(projection);
   if(!U.every(Number.isFinite)||!scale.every(x=>x>0&&Number.isFinite(x))||!C.every(Number.isFinite))
      throw Error('分类权重无效');
   let forwards=0;
   function forward({mean,seen,ms:pool=0}){
      if(!seen||!Number.isInteger(seen)||seen>limit||mean?.length!==32||!mean.every(Number.isFinite)||!mean.some(v=>v!==0))
          throw Error('选区缺少有效的三维特征');
      const begin=performance.now();
      const z=new Float64Array(Q);z[0]=1;z.set(mean,1);
      for(let i=0;i<33;i++)for(let j=0;j<H;j++)z[33+j]+=z[i]*U[i*H+j];
      for(let j=33;j<Q;j++)z[j]=Math.max(z[j],0);
      const y=new Float64Array(D);
      for(let i=0;i<Q;i++){
         const w=z[i]*scale[i];
         if(!w)continue;
         for(let j=0;j<D;j++)y[j]+=w*W[i*D+j]
      }
      let norm=0;for(const a of y)norm+=a*a;
      if(!(norm>1e-20)||!Number.isFinite(norm))throw Error('选区语义向量无效');
      norm=Math.sqrt(norm);
      const feature=Float32Array.from(y,x=>x/norm);
      const start=performance.now(),scores=new Float64Array(159),list=[];
      for(let k=0;k<scores.length;k++){
         let cos=0;
         for(let d=0;d<D;d++)cos+=feature[d]*C[k*D+d];
         scores[k]=cos;list.push({key:k+1,cos})
      }
      list.sort((a,b)=>b.cos-a.cos||a.key-b.key);
      const end=performance.now();
      return {seen,feature,scores,top:list.slice(0,5),gap:list[0].cos-list[1].cos,call:++forwards,
              mlpMs:start-begin,linearMs:end-start,ms:pool+end-begin}
   }
   return {forward,get count(){return forwards}}
 }
 exports.GSNClassifier18={bind}
})(typeof module==='undefined'?self:module.exports);
