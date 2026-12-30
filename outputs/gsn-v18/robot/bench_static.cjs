'use strict';
// Inputs are just view,x,y, prepared before the benchmark. No metric, category,
// target or annotation is loaded. Per-query ID and score hashing is untimed.
const a=require('node:assert/strict'),fs=require('node:fs'),os=require('node:os'),p=require('node:path'),crypto=require('node:crypto');
const {open}=require('./static.cjs');
const local=x=>p.join(__dirname,x);
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const read=x=>JSON.parse(fs.readFileSync(local(x),'utf8'));
const save=(path,obj)=>{const f=local(path);fs.writeFileSync(f+'.part',JSON.stringify(obj));fs.renameSync(f+'.part',f)};
const jobs=read('rays.json'),lock=read('protocol_static.json');
function verify(){
 for(const [file,want]of Object.entries(lock.sha))a.equal(sha(fs.readFileSync(local(file))),want,file);
}
function same(a0,b){
 for(const k of ['id','weight','runner','depth','centerZ','filtered','hits','used'])a.equal(a0[k],b[k],k)
}
function query(runtime,row){
 const [view,x,y]=row;
 const cpu=process.cpuUsage(),start=performance.now();
 const o=runtime.query({view,x,y});
 const end=performance.now(),usage=process.cpuUsage(cpu);
 const pred=o.prediction,t=o.timings;
 const record={view,x,y,seed:o.pick.id,seen:o.pooled.seen,n:o.ids.length,id:sha(o.ids),mean:sha(o.pooled.mean),error:o.reason,
    name:o.category?.zh||'',top1:o.category?.key||0,ids:o.prediction?.top.map(v=>v.key)||[],gap:o.prediction?.gap??null,
    score:pred?sha(pred.scores):'',call:pred?.call??null,elapsed:end-start,cpu:(usage.user+usage.system)/1000,
    ...t,weight:o.pick.weight,runner:o.pick.runner,depth:o.pick.depth,filtered:o.pick.filtered,hits:o.pick.hits,
    used:o.pick.used,tested:o.pick.tested,nodes:o.pick.nodes,events:o.events?.events||0,touched:o.events?.touched||0,
    waves:o.waves.length};
 if(pred){
    a.equal(pred.scores.length,159);a.equal(pred.feature.length,1536);
    const sorted=Array.from(pred.scores,(_,i)=>i+1).sort((i,j)=>pred.scores[j-1]-pred.scores[i-1]||i-j);
    a.deepEqual(record.ids,sorted.slice(0,5));a.equal(record.ids[0],record.top1);
    a(record.seen>0&&o.ids[0]===record.seed&&o.waves.at(-1)===o.ids.length);
 }
 a(t.total<=record.elapsed);
 return record
}
function execute(scene,teacher,mode,index){
 const ready=performance.now(),runtime=open(scene,teacher,{mode}),setup=performance.now()-ready;
 const {warm,measure}=jobs[scene];a.equal(warm.length,5);
 a.equal(runtime.check(),0);
 const history=warm.map(row=>query(runtime,row));
 const rows=measure.map(row=>query(runtime,row));
 const size=process.memoryUsage();
 let calls=0;
 for(const r of [...history,...rows])if(r.call!==null)a.equal(r.call,++calls);
 a.equal(runtime.check(),calls);
 let exact=0,novel=0;
 if(mode!=='reference'){
    for(const [view,x,y]of measure){
      const q={view,x,y};
      const hit=runtime.pick(q),all=runtime.pick(q,{exhaustive:true});
      same(hit,all);exact++
    }
    const [view,x,y]=warm[0],first=runtime.pick({view,x,y});
    const custom=[
      {origin:first.origin,direction:first.direction,up:[0,-1,0],fx:710,fy:655},
      {origin:first.origin.map((v,j)=>v+[.01,-.003,.002][j]),direction:first.direction,up:[.08,-1,.002],fx:784,fy:753},
      {R:[1,0,0,0,1,0,0,0,1],T:[0,0,1],K:[971.25,881.5,385,257],x:301.875,y:416.125},
      {view,x:x+.125,y:y+.0625}];
    for(const q of custom){
       const b=runtime.pick(q);same(b,runtime.pick(q,{exhaustive:true}));novel++;
    }
    a.throws(()=>runtime.query({origin:[0,0,0],direction:[0,0,0],up:[0,-1,0],fx:700,fy:700}));
    a.throws(()=>runtime.query({view,x:-1,y}));
    a.throws(()=>runtime.query({R:[2,0,0,0,1,0,0,0,1],T:[0,0,0],K:[500,500,200,200],x,y}));
 }
 a.equal(calls,runtime.check());
 const result={index,setup,model:runtime.state,history,rows,rss:size.rss,exact,novel,forwards:calls};
 save('prepared/'+scene+'_'+teacher+'_'+mode+'.json',result);
 console.log(index,scene,teacher,mode,rows.length,'calls',calls,'max_ms',Math.max(...rows.map(r=>r.elapsed)).toFixed(2),'rss_mib',Math.round(size.rss/2**20));
}
verify();a.equal(typeof global.gc,'function');fs.mkdirSync(local('prepared'),{recursive:true});
const start=new Date().toISOString(),run=performance.now();
let i=0,g=0;
for(const scene of Object.keys(jobs)){
 for(const teacher of lock.teachers){
   const order=lock.modes;
   for(let k=0;k<order.length;k++){
      global.gc();execute(scene,teacher,order[(k+g)%order.length],i++);
   }
   g++;
 }
}
verify();a.equal(i,96);
save('machine_static.json',{cpu:os.cpus()[0].model,platform:os.platform(),arch:os.arch(),kernel:os.release(),node:process.version,
   threads:os.cpus().length,ram:os.totalmem(),start,end:new Date().toISOString(),seconds:(performance.now()-run)*.001,fields:g,conditions:i});
