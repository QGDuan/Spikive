'use strict';
importScripts('w10splat.js');
let base, workspace={};
function lane13(arg){
 const {w,h,P=1,lane=0,vertices}=arg;
 const n=vertices.length/3,rows=P===1?h:Math.ceil(Math.ceil(h/32)/P)*32,len=rows*w;
 if(!workspace.dominant || workspace.dominant.length!==len){
  workspace.accum=new Float32Array(len*4);
  workspace.dominant=new Float32Array(len)
 }
 if(!workspace.nextDepth||workspace.nextDepth.length<n){
  workspace.nextDepth=new Int32Array(n);workspace.buckets=new Int32Array(65536)
 }
 const raster=new Uint8ClampedArray(len*4),idbuf=new Int32Array(len);
 W10.draw({...arg,...workspace,raster,idbuf});
 return {raster,idbuf,lane}
}
let pool=[];
function drain13(){ for(const t of pool)t.terminate();pool=[] }
function start13(){
 // Keep two cores for decompression, pulse learning, the UI and other tabs.
 const hc=navigator.hardwareConcurrency||2,mem=navigator.deviceMemory||4;
 let p=mem<4||hc<4?1:mem>=8&&hc>=8?Math.min(6,hc-2):2;
 try{
  for(let l=1;l<p;l++){
   const t=new Worker(self.location.href);
   t.onerror=()=>drain13();
   pool.push(t)
  }
 }catch(e){drain13()}
}
function dispatch13(t,part){
 return new Promise((resolve,reject)=>{
  t.onmessage=({data})=>data.error?reject(new Error(data.error)):resolve(data);
  t.onerror=e=>{e.preventDefault();reject(new Error(e.message))};
  t.postMessage({part},[part.vertices.buffer])
 })
}
async function frame13(arg){
 const {w,h,isolated,ids,model}=arg;
 if(!pool.length||!model.sh.codes||w*h<60000||h<128||isolated&&ids.length<3000)return lane13(arg);
 try{
  const parts=Bands13.split(arg,pool.length+1);
  if(parts){
   const pending=pool.map((t,i)=>dispatch13(t,parts[i+1]));
   const result=await Promise.all([lane13(parts[0]),...pending]);
   const raster=new Uint8ClampedArray(4*w*h),idbuf=new Int32Array(w*h);
   Bands13.compose(w,h,result,raster,idbuf);
   return {raster,idbuf}
  }
 }catch(e){drain13()}
 return lane13(arg)
}
self.onmessage=async({data:job})=>{
 try{
  if(job.start){start13();return}
  if(job.part){
   const msg=lane13(job.part);
   self.postMessage(msg,[msg.raster.buffer,msg.idbuf.buffer]);return
  }
  if(job.bind){
   const {model,vertices,axes,camera}=job.bind;
   const n=vertices.length/3;
   if(model.opacity.length!==n||axes.length!==n*6)throw Error('incomplete renderer model');
   base={serial:job.serial,model,vertices,axes,camera}
  }
  if(base?.serial!==job.serial)throw Error('stale renderer geometry');
  const {w,h,shOn,seq}=job;
  const model=shOn?base.model:{...base.model,sh:{...base.model.sh,levels:0}};
  const start=performance.now();
  const {raster,idbuf}=await frame13({...job,...base,model});
  self.postMessage({seq,raster,idbuf,drawMs:performance.now()-start},[raster.buffer,idbuf.buffer]);
 }catch(error){self.postMessage({seq:job.seq,error:error.message})}
}
