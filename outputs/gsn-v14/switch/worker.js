 let geometryThread14,source14,cachedGeometry14;
 function discard14(){
  geometryThread14?.terminate();geometryThread14=source14=null
 }
 function split14(){
  if(typeof Worker!=='function'||!desktop||!(navigator.hardwareConcurrency>=4))return null;
  try{return geometryThread14||=new Worker('decode12.js')}catch{return null}
 }
 function offload14(g,patch,token,cam){
  const separate=split14();
  if(!separate)return Promise.resolve(poseModel(g,patch));
  return new Promise((resolve,reject)=>{
   separate.onmessage=({data})=>data.error||data.type==='error'?reject(Error(data.error||data.message)):resolve(data);
   separate.onmessageerror=()=>reject(Error('invalid geometry message'));
   separate.onerror=e=>{e.preventDefault();reject(Error('geometry worker unavailable'))};
   separate.postMessage({type:'appearance14',base:source14===token?null:g,patch,token,cam});
   source14=token
  }).catch(()=>{discard14();return poseModel(g,patch)})
 }
 function appearance14(q){
  if(q.base)cachedGeometry14={key:q.token,g:q.base,pristine:decodeModel(q.base)};
  const g=cachedGeometry14;
  check(g&&g.key===q.token);
  const model=prime14(corrected14(g.g,g.pristine,q.patch),q.cam);
  post(model,transfer14(model))
 }
