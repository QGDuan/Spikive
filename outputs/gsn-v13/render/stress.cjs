'use strict';
// Numerical unit tests. Deliberately tiny/tall buffers, ties, flipped axes,
// high obliquity, near-plane intersections, zero opacity and isolated IDs.
const {ray,sha}=require('./scene.cjs'),assert=require('node:assert/strict'),fs=require('node:fs');
const a=require(ray+'/w10splat.js'),b=require(process.env.T13+'/new/w10splat.js');
const {split,compose}=global.Bands13;
const out={seed:0x12345678,tests:[]};let state=out.seed;
const rand=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)*2**-32);
function fill(shape){
 const n=320,{w,h,yaw,pitch,size}=shape;
 const vertices=new Float32Array(n*3),axes=new Float32Array(n*6);
 const opacity=new Uint8Array(n),dc=new Float32Array(n*3);
 for(let i=0;i<n;i++){
  const sz=10**(rand()*5-3);
  vertices[i*3]=rand()*4-2;
  vertices[i*3+1]=rand()*4-2;
  vertices[i*3+2]=i<100?2:.05+rand()*4;
  opacity[i]=i%7?Math.floor(rand()*256):i%2;
  for(let k=0;k<3;k++)dc[3*i+k]=rand();
  for(let k=0;k<6;k++)axes[6*i+k]=(rand()-.5)*sz*(k>2&&i%3===0?1e-6:1);
  if(i%9===0)for(let k=0;k<3;k++)axes[6*i+k+3]=axes[6*i+k]
 }
 const frame={x:0,y:0,z:1,d:1},camera={K:[1,.91],R:[1,0,0,0,1,0,0,0,1]};
 const model={opacity,sh:{dc,codes:new Uint8Array(1),books:new Float32Array(1),levels:0}};
 const isolated=!!(shape.test%2),ids=isolated?Int32Array.from({length:n/2},(_,j)=>n-1-j*2):null;
 return {w,h,yaw,pitch,size,focal:.9*w,dx0:.5*w,dy0:.5*h,frame,isolated,ids,camera,model,vertices,axes}
}
function draw(kernel,d){
 const {w,h,P=1,lane=0}=d,n=d.vertices.length/3;
 const len=P===1?w*h:Math.ceil(Math.ceil(h/32)/P)*32*w;
 const raster=new Uint8ClampedArray(len*4),idbuf=new Int32Array(len);
 const nextDepth=new Int32Array(n),buckets=new Int32Array(65536),accum=new Float32Array(len*4),dominant=new Float32Array(len);
 kernel.draw({...d,raster,idbuf,nextDepth,buckets,accum,dominant});
 return {raster,idbuf}
}
for(let test=0;test<96;test++){
 const shape={test,w:65+test%29,h:36+test%113,yaw:test%4?.45-rand():0,pitch:test%4?.90-rand():0,size:1+test%14};
 const d=fill(shape),orig=draw(a,d),single=draw(b,d);
 assert.equal(sha(orig.idbuf),sha(single.idbuf));assert.equal(sha(orig.raster),sha(single.raster));
 const P=2+test%5,fragments=split(d,P).map(v=>draw(b,v));
 const raster=new Uint8ClampedArray(orig.raster.length),idbuf=new Int32Array(orig.idbuf.length);
 compose(d.w,d.h,fragments,raster,idbuf);
 assert.equal(sha(orig.idbuf),sha(idbuf));assert.equal(sha(orig.raster),sha(raster));
 out.tests.push({...shape,P,rgba:sha(raster),ids:sha(idbuf)})
}
fs.writeFileSync('metrics/stress.json',JSON.stringify(out,null,1));
console.log(out.tests.length,'synthetic numerical cases verified');
