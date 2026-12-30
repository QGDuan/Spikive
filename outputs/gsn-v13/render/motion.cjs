'use strict';
const {scene,pose,sha,ray}=require('./scene.cjs'),fs=require('node:fs');
function fromPlay(root){
 const s=fs.readFileSync(root+'/play12.js','utf8'),src=s.slice(s.indexOf('function drawSplats('),s.indexOf('function plot()'));
 return new Function(`const bell=Float32Array.from({length:2305},(_,i)=>Math.exp(-i/512));let model,vertices,axes,frame,yaw,pitch,isolated,result,dominant,accum,idbuf,raster,nextDepth,buckets;
 ${src}
 return (p)=>{({model,vertices,axes,frame,yaw,pitch,isolated,dominant,accum,idbuf,raster,nextDepth,buckets}=p);result=p;drawSplats(p.w,p.h,p.focal,p.dx0,p.dy0,p.size,true)}`)();
}
function suite(draw,sc,x=0){
 const b=scene(sc,'sam2'),p=pose(b,443,293,0,0,3,1),q=pose(b,443,293,.38,-.1,3,1.45);
 for(const pp of [p,q]){
  let ms=[];
  for(let i=0;i<14;i++){
   pp.yaw+=.011;
   const t=performance.now();draw(pp);ms.push((performance.now()-t).toFixed(1))
  }
  console.log(sc,pp.zoom,ms.join(' '),sha(pp.raster).slice(0,6))
 }
}
if(require.main===module){
 const draw=fromPlay(ray);
 for(const sc of ['scan97','garden','horse','truck','room'])suite(draw,sc)
}
module.exports={fromPlay};
