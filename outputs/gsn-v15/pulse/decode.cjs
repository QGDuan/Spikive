/* U14 native rerun and genuinely paired U15 controls. Never read a target mask. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),hash=require('node:crypto').createHash,assert=require('node:assert/strict'),zlib=require('node:zlib');
const [sc,t,condition,dir,input]=process.argv.slice(2);
const gen=path.resolve(__dirname,'..'),v14=path.resolve(gen,'../gsn-v14');
const raw=fs.readFileSync(v14+'/ray/decode12.js','utf8');
function sha(b){return hash('sha256').update(b).digest('hex')}
const full=require(v14+'/ray/decode12.js');
const branches=['','b','c','m','r'];
function staticDecoder(){
 const before='  while(a<b&&b<n){';
 const after=`  let eligible=0;
  const lookup=new Int32Array(K);
  for(let i=1;i<K;i++)lookup[i]=post[i]>=.25?1:0;
  for(let j=0;j<n;j++){
    if(!valid[j]||j===seed)continue;
    eligible++;
    const base=post[codes[j]];if(!lookup[codes[j]])continue;
    const v=dot(seed,j),u=1/(1+Math.exp((threshold-v)*4/Math.max(.05,1-threshold)));
    const score=base*base/(base*base+(1-base)*(1-base));
    const p=.75*score+.25*u;
    const p2=pLift(p,(1-2*cut)*(1-2*z)*Math.min(1,2*base));
    if(p2>=.5)queue[b++]=j;
  }
  return {ids:queue.slice(0,b),waves:[],blocked:0,events:{eligible},propagateMs:0};
  `;
 // Safe skip: if base<.25, p<.325. Its logit can increase by <.5, hence remains negative.
 assert.equal(raw.split(before).length,2);
 return raw.replace(before,after+before)
}
const c='const keep=mode===\'learned\'?memory14[j]:rho;';
assert.equal(raw.split(c).length,2);
const fixedDecay=raw.replace(c,'const keep=rho;');
function variant(src){
 const mod={exports:{}};
 new Function('module',src)(mod);
 return mod.exports;
}
const rules={'':raw,b:raw,c:fixedDecay,m:raw,r:staticDecoder()};
const hashes=Object.fromEntries(branches.map(k=>[k,sha(rules[k])]));
const map=JSON.parse(fs.readFileSync(input)),{rows,n}=map;
const teacher=sc+'_'+t;
const base=condition==='X15'?process.env.FIXED_PLY:condition==='U14'?v14+'/ply':gen+'/ply';
function table(folder){
 const m=JSON.parse(fs.readFileSync(folder+'/'+sc+'/'+t+'.json'));
 const b=fs.readFileSync(folder+'/'+sc+'/'+t+'.ply');
 assert.equal(sha(b),m.ply_sha);assert.equal(m.scene,sc);assert.equal(m.teacher,t);
 const f=new Float32Array(32*m.n),xyz=new Float32Array(3*m.n);
 for(let i=0;i<m.n;i++){
  const off=m.header+i*440;
  for(let k=0;k<32;k++)f[i*32+k]=b.readFloatLE(off+244+4*k);
  for(let k=0;k<3;k++)xyz[i*3+k]=b.readFloatLE(off+4*k);
 }
 assert.equal(sha(f),m.feature_sha);
 return {f,xyz,m}
}
const view=table(base),{f,xyz,m}=view;
assert.equal(n,m.n);
for(const k of ['scene','teacher','ply_sha','feature_sha'])assert.equal(m[k],map[k],k);
function load(file,T){
 const b=fs.readFileSync(file);
 return new T(b.buffer.slice(b.byteOffset,b.byteOffset+b.length))
}
let link,adj;
if(condition==='U15'){
 link={...JSON.parse(fs.readFileSync(dir+'/link.json')),codes:load(dir+'/codes',Uint16Array),W:load(dir+'/gain',Uint8Array)};
 assert.equal(link.feature_sha,m.feature_sha);
 adj=load(dir+'/adj',Uint32Array);
 assert.equal(sha(adj),link.adj_sha)
}else{
 const {loadSynapse}=require(v14+'/code/web12.cjs');
 const archive=JSON.parse(fs.readFileSync(v14+'/models/scale14/'+teacher+'.json'));
 link=loadSynapse(sc,t);
 assert.equal(sha(link.codes),archive.idx);assert.equal(sha(link.W),archive.W);
 if(condition==='I15'||condition==='F15'){
   const parent=load(dir+'/parent',Int32Array);
   assert.equal(parent.length,n);
   const codes=new Uint16Array(n);
   const old=condition==='I15'?table(v14+'/ply'):null;
   if(old)assert.equal(old.m.feature_sha,archive.feature);
   for(let i=0;i<n;i++){
     const j=parent[i];assert(j>=0&&j<link.codes.length);codes[i]=link.codes[j];
     if(old)for(let k=0;k<32;k++)f[32*i+k]=old.f[32*j+k]
   }
   link.codes=codes;adj=load(dir+'/adj',Uint32Array)
 }else{
   assert(condition==='U14'||condition==='X15');
   const target=v14+'/code/web12.cjs',src=fs.readFileSync(target,'utf8')+'\nmodule.exports=base;';
   const local={exports:{}};
   new Function('module','__dirname','require',src)(local,path.dirname(target),require);
   adj=local.exports(sc).graph.adj;
   assert.equal(sha(adj),JSON.parse(fs.readFileSync(v14+'/models/time12/'+teacher+'.json')).adj_sha);
   assert.equal(sha(f),archive.feature)
 }
}
assert.equal(adj.length,n*12);assert.equal(link.codes.length,n);
const inputHash=sha(f);
for(let i=0;i<f.length;i+=32){
 let l=0;for(let k=0;k<32;k++)l+=f[i+k]**2;
 if(l>0){const r=1/Math.sqrt(l);for(let k=0;k<32;k++)f[i+k]*=r}
}
const started=performance.now(),field=sha(f);
const proof={condition,sc,t,n,adj:sha(adj),feature:inputHash,unit:field,xyz:sha(xyz),codes:sha(link.codes),W:sha(link.W),weights:link.weights,read14:link.read14,hashes};
for(const k of (condition==='U14'||condition==='U15'?branches:[''])){
 const tag=condition+k,net=(k==='c'||k==='r'?variant(rules[k]):full).makePure11(
    {n,xyz,adj,...link,read14:k==='b'?[-1,0,0,0]:link.read14},f,k==='m'?'same-odds':'learned-odds');
 const rec=[],fd=fs.openSync(dir+'/'+tag+'.bin','w');
 for(const q of rows){
   const seed=q.seed;
   const cpu=process.cpuUsage(),start=performance.now();
   const out=net.predict(seed);
   const ms=performance.now()-start,delta=process.cpuUsage(cpu);
   const N=out.ids.length,e=out.events||{};
   if(seed>=0){
     assert.equal(seed,out.ids[0]);
     if(k!=='r'){
       assert.equal(out.waves.at(-1),N);
       assert.equal(1+e.same+e.cross+e.terminal,N);
       assert.equal(e.touched,N-1+e.stop+e.wait);
       if(k==='m')assert.equal(e.cross,0);
       if(k==='b')assert.equal(e.terminal,0)
     }
   }else assert.equal(N,0);
   const bytes=Buffer.from(out.ids.buffer,out.ids.byteOffset,out.ids.byteLength);
   fs.writeFileSync(fd,bytes);
   rec.push({seed,N,ms,cpu_ms:(delta.user+delta.system)/1000,waves:out.waves.length,blocked:out.blocked,...e,sha:sha(bytes)})
 }
 fs.closeSync(fd);
 assert.equal(sha(f),field);
 fs.writeFileSync(dir+'/'+tag+'.json',JSON.stringify({proof,stats:net.stats,rec}))
}
console.log(sc,t,condition,rows.length,Math.round(performance.now()-started),'ms')
