'use strict';
// One local decoder in this service's cgroup, on stdin/stdout only.
// Do not expose the shell, a file reader, a network proxy or an arbitrary model name.
const {spawn}=require('node:child_process'),rl=require('node:readline'),path=require('node:path'),os=require('node:os');
let decoder=null;
function send(res,status,data){
 if(res.destroyed||res.writableEnded)return;
 res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','Cross-Origin-Resource-Policy':'same-origin','X-Content-Type-Options':'nosniff','X-GSN-Release':'gsn-v28'});
 res.end(typeof data==='string'?data:JSON.stringify(data));
}
function boot(){
 const dir=path.resolve(__dirname,'../outputs/gsn-v28');
 const py=(process.env.PYTHON||'python3');
 const child=spawn(py,['-B','-u',path.join(dir,'runtime/session.py')],{cwd:dir,stdio:['pipe','pipe','inherit'],env:{...process.env,CUDA_VISIBLE_DEVICES:'',OMP_NUM_THREADS:'1',MKL_NUM_THREADS:'1',OPENBLAS_NUM_THREADS:'1',PYTHONNOUSERSITE:'1'}});
 const instance={child,queue:[],closed:false};decoder=instance;
 function terminate(){
  if(instance.closed)return;
  instance.closed=true;
  if(instance===decoder)decoder=null;
  for(const {res,alarm}of instance.queue){clearTimeout(alarm);send(res,503,{error:'解码进程已重置，请重新点选'})}
  instance.queue.length=0;
  if(child.exitCode===null)child.kill();
 }
 child.on('error',terminate);child.on('close',terminate);child.stdin.on('error',terminate);
 rl.createInterface({input:child.stdout}).on('line',line=>{
  const job=instance.queue.shift();if(!job)return terminate();
  clearTimeout(job.alarm);
  try{const r=JSON.parse(line);send(job.res,r.status||200,line)}
  catch{send(job.res,502,{error:'解码结果不完整'});terminate()}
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
  const runner=decoder||boot();
  if(runner.queue.length>=16)return send(res,429,{error:'队列已满，请稍候'});
  runner.queue.push({res,alarm:setTimeout(runner.terminate,40000)});
  runner.child.stdin.write(JSON.stringify({method,body})+'\n');
 });
};
