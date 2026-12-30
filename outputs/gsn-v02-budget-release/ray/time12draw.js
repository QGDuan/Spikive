'use strict';
importScripts('w10splat.js');
let base, workspace={},native29=null;
function optical32(camera,job){
 if(!job.scale32||job.scale32===1)return camera;
 const K=camera.K.slice();K[1]*=job.scale32;
 return {...camera,K}
}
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
 if(!pool.length||w*h<60000||h<128||isolated&&ids.length<3000)return lane13(arg);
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
// Snapshot only geometry and opacity, on demand, off the interaction thread.
// This low-priority pass never borrows the colour renderer's lane pool.
let matteThread14;
function dispatchMatte14(job){
 function drop(){matteThread14?.terminate();matteThread14=null}
 const fail=e=>{drop();self.postMessage({coverage14:true,seq:job.seq,error:e.message})};
 if(job.coverage14==='cancel'){drop();return}
 if(job.coverage14==='compute'){
  try{
   if(job.bind)base={...job.bind,serial:job.serial};
   if(base?.serial!==job.serial)throw Error('obsolete projection');
   const mask=W10.coverage14({...job,...base,camera:optical32(base.camera,job)});
   self.postMessage({seq:job.seq,mask},[mask.buffer])
  }catch(e){self.postMessage({seq:job.seq,error:e.message})}
  return
 }
 try{
  const start=performance.now();
  const t=matteThread14||=new Worker(self.location.href);
  t.onerror=e=>{e.preventDefault();if(t===matteThread14)fail(e)};
  t.onmessage=({data})=>{
   if(t===matteThread14&&data.seq===job.seq)
    self.postMessage({...data,coverage14:true,ms:performance.now()-start},data.mask?[data.mask.buffer]:[])
  };
  let bind=null;
  if(t.serial14!==job.serial){
   if(!job.bind&&base?.serial!==job.serial)throw Error('unbound projection');
   bind=job.bind||{vertices:base.vertices,axes:base.axes,camera:base.camera,opacity:base.model.opacity};
   t.serial14=job.serial
  }
  t.postMessage({...job,coverage14:'compute',bind},[job.ids.buffer])
 }catch(e){fail(e)}
}

self.onmessage=async({data:job})=>{
 if(job.native29){
  if(job.native29==='drop'){native29=null;return}
  const {words,n,tag}=job.native29;
  if(words.byteLength!==192*n){native29=null;return}
  native29={tag,sh:{dc:new Float32Array(words,0,3*n),books:new Float32Array(words,12*n),levels:1,codes:null}};
  return
 }
 if(job.coverage14){dispatchMatte14(job);return}
 try{
  if(job.motion){drawMotion13(job);return}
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
  if(job.nativeTag&&(!native29||native29.tag!==job.nativeTag||native29.sh.dc.length!==base.vertices.length))throw Error('stale optical payload');
  const sh=job.nativeTag?native29.sh:base.model.sh;
  const model={opacity:base.model.opacity,sh:shOn?sh:{...sh,levels:0}};
  // Native colour uses the black FHGS background only. Leave support,
  // alpha, camera and the legacy point-id raster mathematically untouched.
  const camera=job.nativeTag?{...base.camera,nativeBlack:true}:optical32(base.camera,job);
  const start=performance.now();
  if(job.quality32){
   if(!self.Integrate32)importScripts('integrate32.js');
   const high=await frame13(Integrate32.expand({...job,...base,model,camera}));
   const raster=Integrate32.integrate(high.raster,w,h);
   self.postMessage({seq,raster,drawMs:performance.now()-start},[raster.buffer]);
   return
  }
  const {raster,idbuf}=await frame13({...job,...base,model,camera});
  self.postMessage({seq,raster,idbuf,drawMs:performance.now()-start},[raster.buffer,idbuf.buffer]);
 }catch(error){self.postMessage({seq:job.seq,error:error.message})}
}

// Only the compact moving subset is bound in this dedicated preview worker.
let motionBase13, motionWork13;
const bell=Float32Array.from({length:2305},(_,i)=>Math.exp(-i/512));
function drawMotion13(job){
 if(job.compact){
  motionBase13=job.compact;
  motionBase13.nextDepth=new Int32Array(motionBase13.origin.length);
  motionBase13.buckets=new Int32Array(65536);
 }
 if(!motionBase13||motionBase13.owner!==job.owner)throw Error('stale orbit');
 const {yaw,pitch,frame,w,h,focal,dx0,dy0,size}=job,len0=w*h;
 const {vertices,axes,model,origin,nextDepth,buckets,stride:originalStride}=motionBase13;
 if(!motionWork13||motionWork13.dominant.length!==len0){
  motionWork13={dominant:new Float32Array(len0),accum:new Float32Array(len0*4)}
 }
 const {dominant,accum}=motionWork13;
 const raster=new Uint8ClampedArray(len0*4),idbuf=new Int32Array(len0);
 const quick=true,isolated=false;
 const cs=Math.cos(yaw),sn=Math.sin(yaw),ct=Math.cos(pitch),st=Math.sin(pitch);
 const ca=st*sn,cb=st*cs,cc=ct*sn,cd=ct*cs;
 const {x:X,y:Y,z:Z,d}=frame,near=model.coverage?.2:.015*d,ids=null;
 const half=model.coverage?.5:0,vertical=model.vertical||1;
 const {rgb,opacity,coverage}=model,len=isolated?ids.length:vertices.length/3;
 const cap=Math.max(8,Math.min(w,h)*(quick?.028:.045)),minVar=coverage?.5:.31;
 // Stable thinning is limited to camera motion. Stop or click restores all vertices.
 const stride=1;
 const fscale=size/3*(quick?Math.pow(originalStride,.33):1),clip=coverage?Math.max(w,h):cap*3;
 buckets.fill(-1);dominant.fill(0);accum.fill(0);idbuf.fill(-1);
 for(let k=0;k<len;k+=stride){
  const i=isolated?ids[k]:k,j=3*i;
  const x=vertices[j]-X,y=vertices[j+1]-Y,z=vertices[j+2]-Z;
  const depth=-cc*x+st*y+cd*z+d;
  if(depth<near)continue;
  const focalInv=focal/depth;
  const dx=dx0-half+focalInv*(cs*x+sn*z),dy=dy0-half+vertical*focalInv*(ca*x+ct*y-cb*z);
  if(dx<-clip||dx>=w+clip||dy<-clip||dy>=h+clip)continue;
  const bucket=Math.min(65535,(depth/(depth+d)*65536)|0);
  nextDepth[i]=buckets[bucket];buckets[bucket]=i
 }
 for(let b=0;b<buckets.length;b++)for(let i=buckets[b];i>=0;i=nextDepth[i]){
  const j=i*3,k=i*6,x=vertices[j]-X,y=vertices[j+1]-Y,z=vertices[j+2]-Z;
  const depth=-cc*x+st*y+cd*z+d;
  const nx=(cs*x+sn*z)/depth,ny=(ca*x+ct*y-cb*z)/depth;
  const dx=dx0-half+focal*nx,dy=dy0-half+vertical*focal*ny,s=focal*fscale/depth;
  const ax=axes[k],ay=axes[k+1],az=axes[k+2],bx=axes[k+3],by=axes[k+4],bz=axes[k+5];
  const aD=-cc*ax+st*ay+cd*az,bD=-cc*bx+st*by+cd*bz;
  let u=s*(cs*ax+sn*az-nx*aD),v=s*(ca*ax+ct*ay-cb*az-ny*aD);
  let p=s*(cs*bx+sn*bz-nx*bD),q=s*(ca*bx+ct*by-cb*bz-ny*bD);
  if(model.iso){u=q=model.tangent[k]*s;v=p=0}
  if(coverage){
   // In the fast display subset, conserve projected coverage without
   // changing the source shape, dimensions, click ray or any static splat.
   const mag=coverage[i]?1.18:1.8;
   u*=mag;v*=mag*vertical;p*=mag;q*=mag*vertical
  }
  const limit=coverage?Math.max(cap*2,4*coverage[i]):cap;
  const lenA=u*u+v*v,lenB=p*p+q*q;
  if(lenA>limit*limit){const r=limit/Math.sqrt(lenA);u*=r;v*=r}
  if(lenB>limit*limit){const r=limit/Math.sqrt(lenB);p*=r;q*=r}
  const xx=u*u+p*p+minVar,yy=v*v+q*q+minVar,xy=u*v+p*q;
  const inv=1/(xx*yy-xy*xy),q0=opacity[i]/255,alpha=coverage?Math.min(.99,q0*(2-q0)):q0,tmax=quick?5:9;
  const dyMax=Math.sqrt(tmax*yy);
  const ylo=Math.max(0,Math.ceil(dy-dyMax)),yhi=Math.min(h-1,Math.floor(dy+dyMax));
  const r=rgb[j],g=rgb[j+1],blue=rgb[j+2],sx=yy*inv;
  for(let y=ylo;y<=yhi;y++){
   const diff=y-dy,ty=diff*diff/yy;
   const fx=dx+xy*diff/yy,rx=Math.sqrt((tmax-ty)/sx);
   const lo=Math.max(0,Math.ceil(fx-rx)),hi=Math.min(w-1,Math.floor(fx+rx));
   for(let x=lo;x<=hi;x++){
    const loc=y*w+x,offset=loc*4,w0=1-accum[offset+3];
    if(w0<.003)continue;
    const alphaAt=alpha*bell[(256*(ty+(x-fx)*(x-fx)*sx))|0];
    if(alphaAt<.003)continue;
    const mass=alphaAt*w0;
    accum[offset]+=mass*r;accum[offset+1]+=mass*g;accum[offset+2]+=mass*blue;accum[offset+3]+=mass;
    if(mass>dominant[loc]){idbuf[loc]=origin[i];dominant[loc]=mass}
   }
  }
 }
 for(let j=0;j<raster.length;j+=4){
  const a=accum[j+3],norm=a>0?1/a:0;
  raster[j]=accum[j]*norm;raster[j+1]=accum[j+1]*norm;raster[j+2]=accum[j+2]*norm;raster[j+3]=a*255
 }
 self.postMessage({raster,idbuf},[raster.buffer,idbuf.buffer])
}
