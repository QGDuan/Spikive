'use strict';
const {parentPort}=require('node:worker_threads');
const lib=require('../../spikive-v31/raypick/receptor.cjs');
let field;
parentPort.on('message',body=>{
 try{
  const t=performance.now();
  if(!field||field.scene!==body.scene)field=lib.load(body.scene,'color');
  const start=performance.now(),out=[],rays=[];
  for(const p of body.prompts||[]){
    const row=p.ray?lib.resolve(field,p.ray):{id:p.id};
    if(row.id<0)return parentPort.postMessage({status:422,error:'这一点没有击中可见表面，请换一个位置。'});
    if(out.some(q=>q.id===row.id))return parentPort.postMessage({status:400,error:'已选择同一个三维高斯，请换一个位置。'});
    out.push({id:row.id,label:p.label});
    rays.push({id:row.id,peak:row.peak,views:row.obs,weight:row.w,depth:row.t});
  }
  parentPort.postMessage({rays,body:body.prompts?{...body,prompts:out}:body,
    meta:{resolved_ids:out.map(p=>p.id),ray_ms:performance.now()-start,geometry_ms:start-t,optics_sha:field.sha}});
 }catch(e){console.error(e.message);parentPort.postMessage({status:503,error:'当前光学模型未能通过校验。'})}
});

