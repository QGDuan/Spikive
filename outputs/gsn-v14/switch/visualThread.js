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
   const mask=W10.coverage14({...job,...base});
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
