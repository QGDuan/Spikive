'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// One local decoder in this service's cgroup, on stdin/stdout only.
// Do not expose the shell, a file reader, a network proxy or an arbitrary model name.
const {spawn}=require('node:child_process'),rl=require('node:readline'),path=require('node:path'),os=require('node:os');
let decoder=null;
const {Worker}=require('node:worker_threads');
const sizes=new Map(require('node:fs').readFileSync(path.join(__dirname,'../metrics/support.txt'),'utf8').trim().split('\n').map(x=>{const [s,n]=x.split(' ');return [s,Number(n)]}));
function validRay(r){
 const v=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(z=>Number.isFinite(z)&&Math.abs(z)<1e8);
 if(!r||!v(r.size,2)||!r.size.every(x=>Number.isInteger(x)&&x>0&&x<=32768)||!v(r.K,4)||!v(r.R,9)||!v(r.T,3))return false;
 const [w,h]=r.size;
 if(!Number.isFinite(r.x)||!Number.isFinite(r.y)||r.x<-.5||r.y<-.5||r.x>w-.5||r.y>h-.5||
    r.K[0]<w/100||r.K[1]<h/100||r.K[0]>1e6||r.K[1]>1e6)return false;
 for(let i=0;i<3;i++)for(let j=0;j<=i;j++){
  let z=0;for(let k=0;k<3;k++)z+=r.R[3*i+k]*r.R[3*j+k];
  if(Math.abs(z-(i===j?1:0))>.003)return false;
 }
 return true;
}
function send(res,status,data){
 if(res.destroyed||res.writableEnded)return;
 res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','Cross-Origin-Resource-Policy':'same-origin','X-Content-Type-Options':'nosniff','X-GSN-Release':res.gsnRelease||'gsn-v33s-release'});
 res.end(typeof data==='string'?data:JSON.stringify(data));
}
function boot(){
 const dir=path.resolve(__dirname,'..');
 const py=(process.env.PYTHON||'python3');
 const child=spawn(py,['-B','-u',path.join(__dirname,'runtimeS.py')],{cwd:dir,stdio:['pipe','pipe','inherit'],env:{...process.env,CUDA_VISIBLE_DEVICES:'0',PYTHONDONTWRITEBYTECODE:'1',CUDA_CACHE_PATH:path.join(dir,'work/cuda'),LD_LIBRARY_PATH:(_spData+'/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:')+(process.env.LD_LIBRARY_PATH||''),OMP_NUM_THREADS:'1',MKL_NUM_THREADS:'1',OPENBLAS_NUM_THREADS:'1',PYTHONNOUSERSITE:'1'}});
 const rays=new Worker(path.join(__dirname,"ray.worker.cjs"));
 const instance={child,queue:[],active:null,closed:false};decoder=instance;
 let idle;
 // The decoder speaks ordered JSON lines. Keep one command in the pipe.
 // A tab changing maps can cancel a pending preload before it starts.
 function dispatch(){
  if(instance.closed||instance.active)return;
  const task=instance.queue.shift();
  if(!task){
   idle=setTimeout(terminate,180000);
   idle.unref();return;
  }
  clearTimeout(idle);
  instance.active=task;
  task.alarm=setTimeout(terminate,60000);
  const {method,body}=JSON.parse(task.line);
  if(method==='warm')child.stdin.write(task.line);
  rays.postMessage(body);
 }
 instance.schedule=(method,body,res)=>{
  const line=JSON.stringify({method,body})+'\n';
  const outstanding=[instance.active,...instance.queue].filter(Boolean);
  if(outstanding.reduce((n,t)=>n+t.outputs.size,0)>=16)
    return send(res,429,{error:'队列已满，请稍候'});
  let task=method==='warm'&&outstanding.find(t=>t.line===line);
  if(!task){
   task={line,method,outputs:new Set()};
   const warm=method==='click'?instance.queue.findIndex(t=>t.method==='warm'):-1;
   if(warm<0)instance.queue.push(task);
   else instance.queue.splice(warm,0,task);
  }
  task.outputs.add(res);
  res.once('close',()=>{
   task.outputs.delete(res);
   const i=instance.queue.indexOf(task);
   if(!task.outputs.size&&i>=0)instance.queue.splice(i,1);
  });
  dispatch();
 };
 function terminate(){
  if(instance.closed)return;
  clearTimeout(idle);instance.closed=true;
  if(instance===decoder)decoder=null;
  const pending=[instance.active,...instance.queue].filter(Boolean);
  instance.queue.length=0;instance.active=null;
  for(const task of pending){
    clearTimeout(task.alarm);
    for(const res of task.outputs)send(res,503,{error:'解码进程已重置，请重新点选'});
  }
  if(child.exitCode===null)child.kill();
  rays.terminate();
 }
 child.on('error',terminate);child.on('close',terminate);child.stdin.on('error',terminate);
 rays.on('error',terminate);rays.on('exit',terminate);
 function finish(job){
   if(!job.ray||!job.data)return;
   clearTimeout(job.alarm);instance.active=null;
   const {ray,data}=job;
   const result=ray.status?ray:{...data,...ray.meta,ray_layers:ray.rays};
   const reply=JSON.stringify(result);
   for(const res of job.outputs)send(res,result.status||200,reply);
   dispatch();
 }
 rays.on('message',r=>{
   const job=instance.active;if(!job)return terminate();
   job.ray=r;
   if(job.method==='click'){
    if(!r.status)child.stdin.write(JSON.stringify({method:job.method,body:r.body})+'\n');
    else job.data={};
   }
   finish(job);
 });
 rl.createInterface({input:child.stdout}).on('line',line=>{
  const job=instance.active;if(!job)return terminate();
  try{job.data=JSON.parse(line);finish(job)}catch{terminate()}
 });
 instance.terminate=terminate;
 return instance;
}
module.exports=function(req,res,method){
 const origin=req.headers.origin,host=req.headers.host;
 if(req.method!=='POST'||!['warm','click'].includes(method))return send(res,405,{error:'接口不可用'});
 if((origin&&origin!=='http://'+host)||(req.headers['sec-fetch-site']&&!['same-origin','none'].includes(req.headers['sec-fetch-site'])))return send(res,403,{error:'仅接受本站请求'});
 if(!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return send(res,415,{error:'需要 JSON'});
 let data='',over=false;
 req.setEncoding('utf8');
 req.on('data',part=>{if(!over){data+=part;if(data.length>65536){over=true;send(res,413,{error:'请求过长'})}}});
 req.on('end',()=>{
  if(over||res.destroyed)return;
  let body;
  try{body=JSON.parse(data)}catch{return send(res,400,{error:'无效请求'})}
  const validPoint=p=>p&&Number.isSafeInteger(p.id)&&p.id>=(p.ray?-1:0)&&p.id<sizes.get(body.scene)&&(!('ray' in p)||validRay(p.ray))&&Object.keys(p).every(k=>['id','label','ray'].includes(k))&&(p.label===1||p.label===0);
  if(!body||!sizes.has(body.scene)||body.mode!=='V33'||('level' in body&&!['auto','score','part','middle','whole'].includes(body.level))||
     (method==='click'&&(!Array.isArray(body.prompts)||!body.prompts.length||body.prompts.length>32||!body.prompts.every(validPoint))))
    return send(res,400,{error:'请检查场景、模型和点击位置'});
  const runner=decoder||boot();
  runner.schedule(method,body,res);
 });
};
