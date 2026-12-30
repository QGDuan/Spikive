'use strict';
// Shared visual kernel. Only geometry and appearance enter this worker.
importScripts('w10splat.js');
let base, accum, dominant;
self.onmessage=({data:job})=>{
  try {
    if(job.bind){
      const {model,vertices,axes,camera}=job.bind;
      const n=vertices.length/3;
      if(model.opacity.length!==n||axes.length!==n*6)throw Error('incomplete renderer model');
      base={serial:job.serial,model,vertices,axes,camera,
            nextDepth:new Int32Array(n),buckets:new Int32Array(65536)};
    }
    if(base?.serial!==job.serial)throw Error('stale renderer geometry');
    const {w,h,shOn,seq}=job,len=w*h;
    if(!dominant || dominant.length!==len){
      dominant=new Float32Array(len);accum=new Float32Array(len*4)
    }
    const model=shOn?base.model:{...base.model,sh:{...base.model.sh,levels:0}};
    const raster=new Uint8ClampedArray(len*4),idbuf=new Int32Array(len);
    const start=performance.now();
    W10.draw({...job,...base,model,accum,dominant,idbuf,raster});
    self.postMessage({seq,raster,idbuf,drawMs:performance.now()-start},[raster.buffer,idbuf.buffer]);
  }catch(error){self.postMessage({seq:job.seq,error:error.message})}
};
