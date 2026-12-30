'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// One local decoder in this service's cgroup, on stdin/stdout only.
// Do not expose the shell, a file reader, a network proxy or an arbitrary model name.
const {spawn}=require('node:child_process'),rl=require('node:readline'),path=require('node:path'),os=require('node:os');
let decoder=null;
const allowed=new Set(Object.keys(require('../outputs/spikive-v30/metrics/masked/plan.json')).concat('scan97 scan24 room horse bonsai garden truck lounge'.split(' ')));
function send(res,status,data){
 if(res.destroyed||res.writableEnded)return;
 res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','Cross-Origin-Resource-Policy':'same-origin','X-Content-Type-Options':'nosniff','X-GSN-Release':res.gsnRelease||'gsn-v30-release'});
 res.end(typeof data==='string'?data:JSON.stringify(data));
}
function boot(){
 const dir=path.resolve(__dirname,'../outputs/spikive-v30/free');
 const py=(process.env.PYTHON||'python3');
 const child=spawn(py,['-B','-u',path.join(dir,'code/observed_session.py')],{cwd:dir,stdio:['pipe','pipe','inherit'],env:{...process.env,CUDA_VISIBLE_DEVICES:'0',PYTHONDONTWRITEBYTECODE:'1',CUDA_CACHE_PATH:path.join(dir,'work/cuda'),LD_LIBRARY_PATH:(_spData+'/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:')+(process.env.LD_LIBRARY_PATH||''),OMP_NUM_THREADS:'1',MKL_NUM_THREADS:'1',OPENBLAS_NUM_THREADS:'1',PYTHONNOUSERSITE:'1'}});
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
  child.stdin.write(task.line);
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
 }
 child.on('error',terminate);child.on('close',terminate);child.stdin.on('error',terminate);
 rl.createInterface({input:child.stdout}).on('line',line=>{
  const job=instance.active;if(!job)return terminate();
  instance.active=null;
  clearTimeout(job.alarm);
  try{
   const r=JSON.parse(line);
   for(const res of job.outputs)send(res,r.status||200,line);
   dispatch();
  }catch{
   for(const res of job.outputs)send(res,502,{error:'解码结果不完整'});
   terminate();
  }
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
 req.on('data',part=>{if(!over){data+=part;if(data.length>4096){over=true;send(res,413,{error:'请求过长'})}}});
 req.on('end',()=>{
  if(over||res.destroyed)return;
  let body;
  try{body=JSON.parse(data)}catch{return send(res,400,{error:'无效请求'})}
  const validPoint=p=>p&&Number.isSafeInteger(p.id)&&p.id>=0&&p.id<1048576&&(p.label===1||p.label===0);
  if(!body||!allowed.has(body.scene)||!['V30','Instant','Short'].includes(body.mode)||
     (method==='click'&&(!Array.isArray(body.prompts)||!body.prompts.length||body.prompts.length>32||!body.prompts.every(validPoint))))
    return send(res,400,{error:'请检查场景、模型和点击位置'});
  const runner=decoder||boot();
  runner.schedule(method,body,res);
 });
};
