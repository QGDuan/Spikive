'use strict';
// Use a field's own incoming links and 3D feature centroids for query-dependent addressing.
function query14({n,codes,W,f,K,valid,adj,dot,threshold,post},mode){
 const feat=new Float64Array(K*32),count=new Float64Array(K),mass=new Float64Array(K);
 for(let i=0;i<n;i++)if(codes[i]&&valid[i]){
   const c=codes[i];count[c]++;
   for(let a=0;a<32;a++)feat[c*32+a]+=f[i*32+a]
 }
 for(let i=1;i<K;i++){
   let l=0;for(let a=0;a<32;a++)l+=feat[32*i+a]**2;
   l=1/(Math.sqrt(l)||1);for(let a=0;a<32;a++)feat[32*i+a]*=l;
   let v=0;for(let j=1;j<K;j++)v+=W[K*i+j]**2*count[j];mass[i]=v/(255*255);
 }
 const near=mode.startsWith('local'),num=mode==='pool'?12:mode==='single'?1:3;
 const winners=new Int32Array(num),scores=new Float64Array(num);
 return function(seed){
   const c=codes[seed],p=K*c;post.fill(0);
   if(!c)return;
   winners.fill(0);scores.fill(0);
   for(let i=1;i<K;i++){
      const w=W[i*K+c]/255;if(!w)continue;
      let sim=0;for(let a=0;a<32;a++)sim+=feat[32*i+a]*f[32*seed+a];
      let z=w*Math.exp((sim-1)/(1-threshold));
      if((mode==='reciprocal'||mode==='residual'||mode==='carry'))z*=W[p+i]/255;
      if(mode==='cavity'&&i===c)continue;
      if(mode==='wide')z*=Math.sqrt(mass[i]);
      if(mode==='dense')z/=Math.sqrt(mass[i]||1);
      let l=num-1;if(z<=scores[l])continue;
      while(l>0&&z>scores[l-1]){scores[l]=scores[l-1];winners[l]=winners[l-1];l--}
      winners[l]=i;scores[l]=z
   }
   const total=scores.reduce((a,b)=>a+b,0);
   for(let k=1;k<K;k++){
     const base=W[p+k]/255;let a=0;
     for(let j=0;j<num;j++)a+=scores[j]*W[winners[j]*K+k];
     a=total?a/(255*total):base;
     if(mode==='blend'||mode==='wide'||mode==='dense')a=(a+base)/2;
     if(mode==='admit'||mode==='carry')a=Math.max(a,base); if(mode==='residual')a=(a+base)/2;
     if(mode==='floor')a=Math.min(a,base);
     post[k]=a
   }
   post[c]=1
 }
}
module.exports={query14}
