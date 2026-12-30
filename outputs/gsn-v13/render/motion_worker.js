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
 /* KERNEL */
 self.postMessage({raster,idbuf},[raster.buffer,idbuf.buffer])
}
