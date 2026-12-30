// The immutable colour frame and strongest contributor IDs remain independent
// from this result. A single worker and at most three Float32 coverage planes.
const visibleCache14=new Map();
let visibility14,visSeq14=0,noCoverage14=false;
function cancelCoverage14(reset=false){
 if(reset)visibleCache14.clear();
 if(visibility14||reset){
  clearTimeout(visibility14?.timer);
  try{drawer12?.postMessage({coverage14:'cancel'})}catch{}
  visibility14=null
 }
}
function acceptCoverage14(msg){
 if(!visibility14||msg.seq!==visibility14.seq)return;
 const job=visibility14;
 clearTimeout(job.timer);visibility14=null;
 if(msg.error||msg.mask?.length!==job.area){
  noCoverage14=true;
  console.warn('Using strongest Gaussian for selection display',msg.error||'coverage frame incomplete')
 }else if(job.epoch===epoch&&job.selection===selection12&&job.pose===viewKey12()){
  visibleCache14.set(job.key,{mask:msg.mask,ms:msg.ms.toFixed(2)});
  if(visibleCache14.size>3)visibleCache14.delete(visibleCache14.keys().next().value);
  cloud.dataset.coverageMs=msg.ms.toFixed(2)
 }
 if(!animation14||shot12)queue()
}
function visibleMask14(proj,key,exact,n){
 const eligible=result&&model.sh&&n===result.ids.length&&n&&!busy;
 const token=key+'|'+selection12;
 if(visibility14&&(!eligible||token!==visibility14.key||!exact))cancelCoverage14();
 if(!eligible||!exact||noCoverage14){
  cloud.dataset.coverage14=noCoverage14?'fallback':'dominant';return null
 }
 const cached=visibleCache14.get(token);
 if(cached){
  cloud.dataset.coverage14=animation14?'wave':'alpha';
  cloud.dataset.coverageMs=cached.ms;
  return animation14?null:cached.mask
 }
 cloud.dataset.coverage14='pending';
 if(visibility14||running12||!drawer12)return null;
 const serial=sceneSerial,seq=++visSeq14;
 const same=bound12===(scene()==='local'?-serial:serial);
 const job=visibility14={seq,epoch,pose:viewKey12(),selection:selection12,key:token,area:proj.w*proj.h};
 try{
  const ids=result.ids.slice();
  const bind=same?null:{vertices,axes,camera:camera(),opacity:model.opacity};
  drawer12.postMessage({...proj,seq,serial,coverage14:'begin',bind,frame,yaw,pitch,ids,isolated},[ids.buffer]);
  // Offline clients may still have a renderer without the optional worker.
  job.timer=setTimeout(()=>{
   if(job===visibility14){cancelCoverage14();noCoverage14=true;queue()}
  },3500)
 }catch(e){acceptCoverage14({seq,error:e.message})}
 return null
}
