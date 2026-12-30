'use strict';
const {ray,cfg,scene,pose,sha}=require('./scene.cjs'),{fromPlay}=require('./motion.cjs'),fs=require('node:fs'),path=require('node:path'),wt=require('node:worker_threads'),assert=require('node:assert/strict');
const draw=fromPlay(ray),motion=fs.readFileSync('motion.js','utf8');
const bind=new Function(`let motionWorker13, motionBound13, inMotion13,vertices,axes,model,isolated,result;
function failMotion13(){ throw Error('cannot send') }
${motion.slice(motion.indexOf('function sendMotion13'),motion.indexOf('function moving13'))}
return (worker,b,owner,params,only)=>{ motionWorker13=worker; ({vertices,axes,model}=b);
 isolated=!!only; result={ids:only};sendMotion13({owner,params}) }`)();
const worker=new wt.Worker(path.resolve('nodeworker.cjs'),{workerData:{file:process.env.T13+'/new/time12draw.js',hc:4,mem:4}});
let rec=[];
async function run(){
 for(const sc of Object.keys(cfg.catalog)){
  const b=scene(sc,'sam2');
  for(let i=0;i<9;i++){
   const ids=i<6?null:Int32Array.from({length:12000},(_,j)=>Math.floor(j*b.model.opacity.length/12000));
   const k=i<6?sc:sc+'/iso';
   const p=pose(b,443,293,.06*i,-.02*i,3,1+.05*i,0,0,ids);
   const {w,h,frame,focal,dx0,dy0,yaw,pitch,size}=p;
   const t=performance.now();draw(p);const main=performance.now()-t;
   const request={owner:k,w,h,frame,focal,dx0,dy0,yaw,pitch,size,motion:true};
   const promise=new Promise(resolve=>worker.once('message',resolve));
   const start=performance.now();bind(worker,b,k,request,ids);
   const mainNew=performance.now()-start;
   const resp=await promise,wall=performance.now()-start;
   assert(!resp.error,resp.error);assert.equal(sha(resp.raster),sha(p.raster));assert.equal(sha(resp.idbuf),sha(p.idbuf));
   rec.push({sc,i,iso:!!ids,main,mainNew,wall,rgba:sha(p.raster),ids:sha(p.idbuf)});
  }
  console.log(sc,rec.length)
 }
 fs.writeFileSync('metrics/motion.json',JSON.stringify(rec,null,1));
}
run().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>worker.terminate())
