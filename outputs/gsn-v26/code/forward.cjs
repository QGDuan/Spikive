'use strict';
// One field and one ordered set of 3-D seed IDs. No views, picture, category or mask.
const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const at=process.argv[2],r=JSON.parse(fs.readFileSync(at+'/req.json'));
function read(name,T){
 const b=fs.readFileSync(at+'/'+name);assert.equal(sha(b),r.sha[name]);
 return new T(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength))
}
const xyz=read('xyz',Float32Array),f=read('f',Float32Array),adj=read('adj',Uint32Array),n=xyz.length/3;
for(let i=0;i<f.length;i+=32){
 let v=0;for(let j=i;j<i+32;j++)v+=f[j]**2;
 if(v>0){v=1/Math.sqrt(v);for(let j=i;j<i+32;j++)f[j]*=v}
}
function dot(i,j){let v=0;for(let a=0;a<32;a++)v+=f[32*i+a]*f[32*j+a];return Math.max(-1,Math.min(1,v))}
const isolated=r.method==='U14';
let link;
if(isolated) {
 // This code path runs only in a separate reference process after model locking.
 link=require(r.reference).loadSynapse(r.scene,r.teacher);
 assert.deepEqual(link.weights,r.w);assert.deepEqual(link.read14,r.end)
} else {
 link={codes:read('codes',Uint16Array),W:read('W',Uint8Array),weights:r.w,read14:r.end}
}
const capacity=new Float64Array(n);
const corr=new Float64Array(n),divisive=new Float64Array(n);
if(r.stage){
 link.bridge=read('bridge',Uint32Array);link.stage=r.stage;
 if(r.stage>=2){
   link.wide=read('scale',Uint8Array);link.sourceRow=read('sourceRow',Float64Array);
   if(r.stage>=3){link.localBias=read('bias',Float64Array);link.gates=r.gates}
 }
}
const src=fs.readFileSync(r.core,'utf8');assert.equal(sha(src),r.core_sha);
function instrument(source,early){
 // Diagnostic views live only until the next independent query.
 let text=source.replace('return {ids:queue.slice(0,b),waves','return {contacts:readout14.subarray(0,num14),cached,dot,ids:queue.slice(0,b),waves');
 assert.notEqual(text,source);
 if(early){
  const a=r.stage?'need[j]=required(p,cs,j);':'need[j]=required(p,cs);';
  assert(text.includes(a));
  // Strict bound. A nonnegative upper bound is never a sufficient condition to fire.
  text=text.replace(a,a+'if (need[j]>capacity[j]+1e-8) need[j]=-1;')
 }
 const mod={exports:{}};
 new Function('module','require','capacity','corr','divisive',text)(mod,require,capacity,corr,divisive);
 return mod.exports.makePure11({n,xyz,adj,...link},f,'learned-odds')
}
const early=r.method==='F25'||!!r.stage;
const t0=performance.now(),net=instrument(src,early);net.finish();
const t1=performance.now();
const {row,local}=net.d;
for(let i=0;i<n;i++){
 for(let k=row[i];k<row[i+1];k++){
  const p=local[k],j=p>>>12,q=p&4095;if(!q||i===j)continue;
  // Include all incoming arcs, even parallel arcs and sources that may never fire.
  capacity[j]+=q/4095*(1+dot(i,j))*.5
 }
}
if(r.stage)for(let i=0;i<n;i++){
 const p=link.bridge[i],j=p>>>12;if(p)capacity[j]+=(p&4095)/4095*(1+dot(i,j))*.5
}
const t2=performance.now(),h=net.stats;
const check=r.check?instrument(src,false):null;if(check)check.finish();
const out=[];const [b,beta,gamma,G]=r.w;
for(let q=0;q<r.seeds.length;q++){
 const seed=r.seeds[q];const a=net.predict(seed);
 const ids=a.ids,ev=a.events||{same:0,cross:0,terminal:0,stop:0,wait:0};
 const active=ids.length-ev.terminal;
 assert.equal(active,Number(seed>=0)+ev.same+ev.cross);
 assert.equal(a.contacts?.length??0,ev.touched||0);
 if(check){const s=check.predict(seed);assert.equal(sha(s.ids),sha(ids));assert.deepEqual(s.waves,a.waves);assert.equal(s.events.cross,ev.cross)}
 const touched=new Uint8Array(Math.ceil(n/8)),fired=touched.slice();
 if(seed>=0)touched[seed>>3]|=128>>(seed&7);
 for(let l=0;l<active;l++){const j=ids[l];fired[j>>3]|=128>>(j&7)}
 let block=0,extra=0,wait=0,neutral=0,peak=-1e9;
 for(const j of a.contacts||[]){
  touched[j>>3]|=128>>(j&7);
  const B=b+beta*(2*a.cached[j]-1)+gamma*a.dot(seed,j)+corr[j],hi=B+G,cap=capacity[j],U=B+G*cap/(1+cap+divisive[j]);
  const sent=(fired[j>>3]&(128>>(j&7)))!==0;
  assert(!sent||U>=-1e-7);
  if(hi<=0&&B<0) block++;else if(U<0)extra++;else if(!sent)wait++;
  if(B>=0)neutral++;peak=Math.max(peak,U)
 }
 for(const id of ids)assert(touched[id>>3]&(128>>(id&7)));
 fs.writeFileSync(at+'/ids'+q,ids);
 fs.writeFileSync(at+'/touch'+q,touched);fs.writeFileSync(at+'/fire'+q,fired);
 out.push({q,seed,ids:sha(ids),n:ids.length,active,ms:a.anchorMs+a.propagateMs,query:a.anchorMs,propagation:a.propagateMs,
   waves:a.waves,ev,block,extra,wait,neutral,peak:peak>-1e8?peak:null})
}
fs.writeFileSync(at+'/result.json',JSON.stringify({method:r.method,n,prep_ms:t1-t0,capacity_ms:t2-t1,
 code:sha(link.codes),W:sha(link.W),graph:sha(adj),cap:sha(capacity),stats:h,out}))
