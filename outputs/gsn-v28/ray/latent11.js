'use strict';
// One post-click head for every teacher. Neither training cameras nor stored class IDs enter this module.
(function(host){
 const hidden=128,rows=33+hidden,d=1536;
 function unpack(raw,txt,n){
  if(!n||raw.byteLength!==264836||!txt.byteLength||txt.byteLength%(4*d))throw Error('三维读出维度不符');
  const u=new Float32Array(raw,0,33*hidden);
  const scale=new Float32Array(raw,4*33*hidden,rows);
  const out=new Int8Array(raw,4*(33*hidden+rows),rows*d);
  const text=new Float32Array(txt);
  if(!scale.every(v=>v>0&&Number.isFinite(v))||!u.every(Number.isFinite))throw Error('读出参数无效');
  return {n,u,scale,out,text}
 }
 function match(bank,pooled){
  const begin=performance.now(),{mean,seen}=pooled;
  const elapsed=()=>performance.now()-begin+pooled.ms;
  if(!seen)return {seen:0,top:[],ms:elapsed()};
  if(mean.length!==32||seen>bank.n||!mean.every(Number.isFinite))throw Error('三维向量不匹配');
  const a=new Float64Array(rows);
  a[0]=1;a.set(mean,1);
  for(let i=0;i<33;i++){
   const x=a[i];for(let j=0;j<hidden;j++)a[33+j]+=x*bank.u[i*hidden+j]
  }
  const y=new Float64Array(d);
  for(let i=0;i<rows;i++){
   if(i>=33&&a[i]<=0)continue;
   const x=a[i]*bank.scale[i],start=i*d;
   for(let j=0;j<d;j++)y[j]+=x*bank.out[start+j]
  }
  let r=0;for(const v of y)r+=v*v;
  if(!Number.isFinite(r)||r<1e-20)return {seen:0,top:[],ms:elapsed()};
  const norm=Math.sqrt(r),feature=Float32Array.from(y,v=>v/norm),list=[];
  for(let first=0;first<bank.text.length;first+=d){
   let cos=0;for(let j=0;j<d;j++)cos+=feature[j]*bank.text[first+j];
   list.push({key:1+first/d,cos})
  }
  list.sort((a,b)=>b.cos-a.cos);
  return {feature,seen,top:list.slice(0,5),gap:list[0].cos-list[1].cos,ms:elapsed()}
 }
 host.Latent11={unpack,match}
})(typeof module==='undefined'?self:module.exports)
