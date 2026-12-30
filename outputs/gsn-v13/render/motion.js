// The temporary moving frame is never used to pick a Gaussian or export a screenshot.
// One request in flight and one replaceable pose keep the input queue bounded.
let motionWorker13, motionDisabled13=false, motionBound13, inMotion13, queuedMotion13, preview13;
const motionOwner13=()=>[epoch,sceneSerial,isolated?selection12:0,isolated].join('/');
function stopMotion13(){
 motionWorker13?.terminate();
 motionWorker13=motionBound13=inMotion13=queuedMotion13=preview13=null
}
function failMotion13(){
 stopMotion13();motionDisabled13=true;queue()
}
function sendMotion13(job){
 const w=motionWorker13,transfer=[];
 const {owner,params}=job;
 try{
  if(motionBound13!==owner){
   const ids=isolated?result.ids:null,n=ids?ids.length:vertices.length/3;
   const stride=Math.max(1,Math.ceil(n/45000)),m=Math.ceil(n/stride);
   const xyz=new Float32Array(m*3),dirs=new Float32Array(m*6);
   const rgb=new Uint8Array(m*3),opacity=new Uint8Array(m),origin=new Int32Array(m);
   const tangent=model.iso?new Float32Array(m*6):null;
   for(let i=0,a=0;i<n;i+=stride,a++){
    const k=ids?ids[i]:i,x=3*a,y=3*k;
    origin[a]=k;opacity[a]=model.opacity[k];
    if(tangent)tangent[2*x]=model.tangent[2*y];
    for(let j=0;j<3;j++){
     xyz[x+j]=vertices[y+j];rgb[x+j]=model.rgb[y+j];
     dirs[2*x+j]=axes[2*y+j];dirs[2*x+j+3]=axes[2*y+j+3]
    }
   }
   params.compact={owner,stride,origin,vertices:xyz,axes:dirs,model:{rgb,opacity,iso:!!tangent,tangent}};
   transfer.push(origin.buffer,xyz.buffer,dirs.buffer,rgb.buffer,opacity.buffer);
   if(tangent)transfer.push(tangent.buffer);
   motionBound13=owner
  }
  inMotion13=job;w.postMessage(params,transfer)
 }catch(e){failMotion13()}
}
function moving13(proj,key){
 const owner=motionOwner13();
 if(motionDisabled13)return null;
 const current=preview13?.owner===owner&&preview13.w===proj.w&&preview13.h===proj.h?preview13:null;
 if(!orbiting)return current?.key===key?current:null;
 if(!motionWorker13){
  try{
   const w=new Worker('time12draw.js');motionWorker13=w;
   w.onerror=e=>{if(w===motionWorker13){e.preventDefault();failMotion13()}};
   w.onmessage=({data})=>{
    if(w!==motionWorker13||!inMotion13)return;
    const job=inMotion13;inMotion13=null;
    if(data.error||data.idbuf?.length!==job.params.w*job.params.h||data.raster?.length!==4*job.params.w*job.params.h){
     failMotion13();return
    }
    if(job.owner===motionOwner13()&&active12===epoch){
     preview13={owner:job.owner,key:job.key,w:job.params.w,h:job.params.h,rgba:data.raster,ids:data.idbuf};
     if(orbiting)queue()
    }
    const next=queuedMotion13;queuedMotion13=null;
    if(orbiting&&next?.owner===motionOwner13()&&next.key!==job.key)sendMotion13(next)
   }
  }catch(e){failMotion13();return null}
 }
 if(current?.key===key||inMotion13?.key===key)queuedMotion13=null;
 else{
  const job={owner,key,params:{motion:true,owner,...proj,frame,yaw,pitch}};
  if(!inMotion13)sendMotion13(job);else queuedMotion13=job
 }
 return current
}
