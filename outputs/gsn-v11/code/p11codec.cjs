'use strict';
const F=Math.fround;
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
function decodeModel(g){
 const {order,range,shape,dcrange,shcodes,shbooks}=g,n=order.length;
 const xyz=new Float32Array(n*3),rgb=new Uint8ClampedArray(n*3),dc=new Float32Array(n*3);
 const tangent=new Float32Array(6*n),opacity=new Uint8Array(n);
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
  const az=shape[3*n+j]*Math.PI/128,theta=shape[4*n+j]*Math.PI/510,turn=shape[5*n+j]*Math.PI/256;
  const r=Math.exp(range[0]+shape[j]*range[1]),q=r*Math.exp(-shape[n+j]*range[2]);
  const cp=Math.cos(az),sp=Math.sin(az),ct=Math.cos(theta),st=Math.sin(theta),c=Math.cos(turn),s=Math.sin(turn);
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
function posePicks(common,patch){
 const picks={};
 for(const c of common.cameras){
  const ids=common.picks[c.view];
  check(ids?.length===c.size[0]*c.size[1]);
  picks[c.view]=corrected(ids,'pick'+c.view,patch,true)
 }
 return picks
}
function prepare(shared,order,cameras){
 const n=order.length,adj=new Uint32Array(n*12),picks={};
 check(shared.adj.length===12*n);
 for(let i=0;i<n;i++){
  const j=order[i];
  for(let k=0;k<12;k++){
   const z=shared.adj[12*i+k],q=i+((z>>>1)^-(z&1));
   adj[12*j+k]=order[q]
  }
 }
 for(const c of cameras)if(shared['pick'+c.view])picks[c.view]=shared['pick'+c.view];
 return {n,order,adj,cameras,picks}
}
function features(d,n,order){
 const levels=d.codes.length/n,book=Float32Array.from(d.books,halfword);
 check(Number.isInteger(levels)&&levels>0&&book.length===levels*256*32);
 const f=new Float32Array(n*32);
 for(let i=0;i<n;i++){
  const dst=order[i]*32;
  for(let m=0;m<levels;m++){
   const p=32*(256*m+d.codes[m*n+i]);
   for(let k=0;k<32;k+=4){
    f[dst+k]+=book[p+k];f[dst+k+1]+=book[p+k+1];
    f[dst+k+2]+=book[p+k+2];f[dst+k+3]+=book[p+k+3]
   }
  }
  let l=0;for(let k=0;k<32;k++)l+=f[dst+k]**2;
  if(l>0){l=1/Math.sqrt(l);for(let k=0;k<32;k++)f[dst+k]*=l}
 }
 return f
}
module.exports={decodeArrays,prepare,features,poseModel,posePicks};
