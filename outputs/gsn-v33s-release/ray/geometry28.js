'use strict';
// Renderer-only entry point. The camera hit maps and browser splats have the
// original SAM2 PLY row order. No W14 field, graph, head or label is loaded.
// Geometry codec below matches worker18.js so switching decoders cannot move
// a clicked surface. Hit maps are calibrated to the original reference photo.
importScripts('cache12.js');
function check(ok,reason='场景数据不完整'){if(!ok)throw Error(reason)}
function decodeArrays(meta,bytes){
 const types={'|i1':Int8Array,'<i2':Int16Array,'|u1':Uint8Array,'<u2':Uint16Array,'<f4':Float32Array,'<f8':Float64Array,'<i4':Int32Array,'<u4':Uint32Array};
 check(bytes.length===meta.raw);
 const o={};
 for(const [key,[off,t,n,trans]] of Object.entries(meta.map)){
  const T=types[t],size=T.BYTES_PER_ELEMENT;
  check(T&&off>=0&&n>=0&&off+n*size<=bytes.length);
  if(!trans&&size===1){o[key]=bytes.subarray(off,off+n);continue}
  const a=o[key]=new T(n),dest=new Uint8Array(a.buffer);
  if(!trans)dest.set(bytes.subarray(off,off+size*n));
  else for(let c=0;c<size;c++)for(let j=0;j<n;j++)dest[j*size+c]=bytes[off+c*n+j];
 }
 return o
}
function halfword(h){
 const exponent=(h>>10)&31;
 return ((h&32768)?-1:1)*(exponent?(1024+(h&1023))*2**(exponent-25):(h&1023)*2**(-24))
}
// All angular and log-scale inputs in the web geometry are bytes.
// Precompute their double-precision values once per geometry decode.
const angle13=(()=>{
 const f=fn=>Float64Array.from({length:256},(_,i)=>fn(i));
 return {
  azc:f(i=>Math.cos(i*Math.PI/128)),azs:f(i=>Math.sin(i*Math.PI/128)),
  thc:f(i=>Math.cos(i*Math.PI/510)),ths:f(i=>Math.sin(i*Math.PI/510)),
  rzc:f(i=>Math.cos(i*Math.PI/256)),rzs:f(i=>Math.sin(i*Math.PI/256))
 }
})();

function decodeModel(g){
 const {order,range,shape,dcrange,shcodes,shbooks}=g,n=order.length;
 const xyz=new Float32Array(n*3),rgb=new Uint8ClampedArray(n*3),dc=new Float32Array(n*3);
 const tangent=new Float32Array(6*n),opacity=new Uint8Array(n);
 const r13=Float64Array.from({length:256},(_,i)=>Math.exp(range[0]+i*range[1]));
 const q13=Float64Array.from({length:256},(_,i)=>Math.exp(-i*range[2]));
 const levels=shcodes.length/n,books=Float32Array.from(shbooks,halfword),codes=new Uint8Array(n*levels);
 check(Number.isInteger(levels)&&books.length===levels*256*45&&shape.length===6*n);
 for(let j=0;j<n;j++){
  const i=order[j],k=6*i;
  for(let a=0;a<3;a++){
   const idx=3*(j>>7)+a;
   xyz[3*i+a]=g.xyz0[idx]+g.xyz[3*j+a]*g.xyz1[idx];
   dc[3*i+a]=dcrange[0]+dcrange[1]*g.dc[a*n+j];
   rgb[3*i+a]=255*dc[3*i+a]
  }
  for(let l=0;l<levels;l++)codes[levels*i+l]=shcodes[n*l+j];
  const az=shape[3*n+j],theta=shape[4*n+j],turn=shape[5*n+j];
  const r=r13[shape[j]],q=r*q13[shape[n+j]];
  const cp=angle13.azc[az],sp=angle13.azs[az],ct=angle13.thc[theta],st=angle13.ths[theta],c=angle13.rzc[turn],s=angle13.rzs[turn];
  tangent[k]=r*(-c*sp-s*cp*ct);tangent[k+1]=r*(c*cp-s*sp*ct);tangent[k+2]=r*s*st;
  tangent[k+3]=q*(s*sp-c*cp*ct);tangent[k+4]=q*(-s*cp-c*sp*ct);tangent[k+5]=q*c*st;
  opacity[i]=shape[2*n+j]
 }
 return {xyz,rgb:new Uint8Array(rgb.buffer),tangent,opacity,sh:{dc,books,codes,levels}}
}
// Differences are applied to a fresh copy of the immutable RGB lattice.
// Geometry is quantized on that lattice. Pixel hits use full precision source IDs.
function corrected(base,key,patch,absolute=false){
 const a=base.slice();
 if(!patch)return a;
 const idx=patch[key+'Run'],d=patch[key+'Val'];check(idx.length===d.length);
 let pos=-1;
 for(let k=0;k<idx.length;k++){
  pos+=idx[k];check(pos>=0&&idx[k]!==0&&pos<a.length);
  a[pos]=absolute?d[k]:a[pos]+d[k]
 }
 return a
}
function poseModel(base,patch){
 if(!patch)return decodeModel(base);
 const g={...base};
 for(const key of ['shape','xyz','dc'])g[key]=corrected(base[key],key,patch);
 return decodeModel(g)
}
function camera14({xyz,tangent},{R,T,view}){
 const n=xyz.length/3,vertices=new Float32Array(3*n),axes=new Float32Array(6*n);
 const [r0,r1,r2,r3,r4,r5,r6,r7,r8]=R, [tx,ty,tz]=T;
 for(let i=0;i<n;i++){
  const j=3*i,x=xyz[j],y=xyz[j+1],z=xyz[j+2];
  vertices[j]=r0*x+r1*y+r2*z+tx;
  vertices[j+1]=r3*x+r4*y+r5*z+ty;
  vertices[j+2]=r6*x+r7*y+r8*z+tz;
  const k=6*i;
  for(let a=k;a<k+6;a+=3){
   const b=tangent[a],c=tangent[a+1],e=tangent[a+2];
   axes[a]=r0*b+r1*c+r2*e;
   axes[a+1]=r3*b+r4*c+r5*e;
   axes[a+2]=r6*b+r7*c+r8*e
  }
 }
 return {vertices,axes,view}
}
function transfer14(m){
 const {xyz,rgb,opacity,tangent,sh,initial14:c,render14:r}=m;
 const buffers=[xyz.buffer,rgb.buffer,opacity.buffer,tangent.buffer,sh.dc.buffer,sh.codes.buffer,sh.books.buffer];
 if(c)buffers.push(c.vertices.buffer,c.axes.buffer);
 if(r)buffers.push(r.vertices.buffer,r.axes.buffer,r.model.sh.dc.buffer,r.model.sh.codes.buffer,r.model.sh.books.buffer,r.model.opacity.buffer);
 return buffers
}
function prime14(m,cam){
 if(!cam)return m;
 const c=m.initial14=camera14(m,cam);
 const {sh,opacity}=m;
 // Allocate the renderer's copy here so the UI only forwards ownership.
 m.render14={vertices:c.vertices.slice(),axes:c.axes.slice(),camera:cam,model:{opacity:opacity.slice(),sh:{dc:sh.dc.slice(),books:sh.books.slice(),codes:sh.codes.slice(),levels:sh.levels}}};
 return m
}

function posePicks(common,patch){
 const picks={};
 for(const c of common.cameras){
  const ids=common.picks[c.view];
  check(ids?.length===c.size[0]*c.size[1]);
  picks[c.view]=corrected(ids,'pick'+c.view,patch,true)
 }
 return picks
}
self.onmessage=async({data:q})=>{
 if(q.type==='park')return;
 try{
  check(q.teacher==='sam2'&&!q.file&&['load','teacher'].includes(q.type),'需要内置 SAM 2.1 场景');
  const start=performance.now(),sc=q.scene,t=q.teacher,pack=q.manifest[sc+'-'+t];
  const files=['-gs','-sam2-pose','-geo'].map(k=>q.manifest[sc+k]);
  check(pack.teacher===t&&files[1].teacher===t&&files.every(m=>m.n===pack.n&&m.raw<=256e6&&m.parts.every(p=>/^[a-z0-9-]+\.bin$/.test(p))));
  const total=files.reduce((s,m)=>s+m.packed,0);
  let done=0;
  const promises=files.map(async m=>{
   const raw=await W10read(m,'data10/','high',b=>self.postMessage({type:'progress',done:done+=b,total}));
   return decodeArrays(m,new Uint8Array(raw))
  });
  const [base,patch,geo]=await Promise.all(promises);
  const model=prime14(poseModel(base,patch),q.cameras.find(c=>c.view===q.view14));
  self.postMessage({type:'cloud',teacher:t,owner14:'free30/'+pack.geometrySha,...model},transfer14(model));
  const picks=posePicks({cameras:q.cameras,picks:Object.fromEntries(q.cameras.map(c=>[c.view,geo['pick'+c.view]]))},patch);
  self.postMessage({type:'loaded',teacher:t,picks,n:pack.n,engine:'V30',timing:{total:performance.now()-start}},Object.values(picks).map(x=>x.buffer))
 }catch(e){self.postMessage({type:'error',message:e.message})}
};
