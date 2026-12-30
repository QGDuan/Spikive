'use strict';
// Run using the shipped worker as a CommonJS module, on native SAM1 features.
// Nothing is written into any release, model, serving path, or paper package.
const fs=require('fs'),assert=require('assert/strict'),crypto=require('crypto'),path=require('path');
const o=path.dirname(__dirname),v=o+'/gsn-v14',worker=o+'/gsn-v18/ray/worker18.js';
const sc=process.argv[2],t='sam1',tag=sc+'_'+t,sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const file=v+'/code/web12.cjs',proxy={exports:{}};
new Function('module','__dirname','require',fs.readFileSync(file,'utf8')+'\nmodule.exports={base,loadSynapse};')(proxy,path.dirname(file),require);
const adj=proxy.exports.base(sc).graph.adj,link=proxy.exports.loadSynapse(sc,t);
const key=require(v+'/models/scale14/'+tag+'.json'),st=require(v+'/models/time12/'+tag+'.json');
assert.equal(sha(link.codes),key.idx);assert.equal(sha(link.W),key.W);assert.equal(sha(adj),st.adj_sha);
const src=v+'/ply/'+sc+'/'+t,m=require(src+'.json'),raw=fs.readFileSync(src+'.ply'),n=m.n;
assert.equal(sha(raw),m.ply_sha);
const f=new Float32Array(n*32),xyz=new Float32Array(n*3);
for(let i=0;i<n;i++){
 const j=m.header+440*i;
 for(let k=0;k<3;k++)xyz[i*3+k]=raw.readFloatLE(j+4*k);
 for(let k=0;k<32;k++)f[i*32+k]=raw.readFloatLE(j+244+4*k)
}
assert.equal(sha(f),key.feature);assert.equal(sha(f),m.feature_sha);
for(let i=0;i<32*n;i+=32){let w=0;for(let k=0;k<32;k++)w+=f[i+k]**2;
 if(w>0){w=1/Math.sqrt(w);for(let k=0;k<32;k++)f[i+k]*=w}}
const inputs={n,xyz,adj,...link},live=require(worker).makePure11;
const kernel=live(inputs,f,'learned-odds'), same=live(inputs,f,'same-odds');
const flat=live(inputs,f,'flat-odds');
const probe={records:new Map(),trace:[],target:-1},temp={exports:{}};
let text=fs.readFileSync(worker,'utf8');
const digest=sha(text);
function once(a,b){assert.equal(text.split(a).length,2,a);text=text.replace(a,b)}
// Include later same-tick senders that the real early exit would skip.
// This diagnostic does not change the sender set or any readout.
once('if(!w||done[j]===epoch)continue;',`if(!w)continue;
if(done[j]===epoch){
 const r=probe.records.get(j);
 if(r&&r.t===t) r.full+=w/4095*(1+Math.max(-1,Math.min(1,dot(id,j))))*.5;
 continue
}`);
once('if (now[j]>=need[j]) {same++;return 1}',`if(j===probe.target)probe.trace.push({t,current:now[j],old:old[j],need:need[j],rho:memory14[j],gain});
if (now[j]>=need[j]) {same++;return 1}`);
once('if (now[j]+old[j]>=need[j]) {cross++;return 2}',`if (now[j]+old[j]>=need[j]) {
probe.records.set(j,{t,full:now[j],need:need[j]});cross++;return 2}`);
new Function('module','probe','require',text)(temp,probe,require);
const observed=temp.exports.makePure11(inputs,f,'learned-odds');
// A different in-memory instrument for a single-receiver intervention.
let localNet;
const control={j:-1};
if(sc==='bonsai'){
 const target={exports:{}};
 once("const keep=mode==='learned'?memory14[j]:rho;", "const keep=j===control.j?0:(mode==='learned'?memory14[j]:rho);");
 new Function('module','probe','require','control',text)(target,probe,require,control);
 localNet=target.exports.makePure11(inputs,f,'learned-odds')
}
const core=a=>a.ids.subarray(0,a.ids.length-a.events.terminal);
function spikeTime(a,j){
 const ix=core(a).indexOf(j);
 return ix<0?null:a.waves.findIndex(stop=>ix<stop)
}
const mask=new Uint8Array(n);
function diff(a,b){
 for(const k of a)mask[k]=1;
 let added=0;for(const k of b)added+=1-mask[k];
 for(const k of a)mask[k]=0;
 const missing=a.length+added-b.length;
 return {added,missing}
}
for(const z of require('./queries.json')[sc]){
 probe.records.clear();probe.trace=[];
 probe.target=sc==='bonsai'?({0:267956,35:174046}[z.q]??-1):-1;
 const a=kernel.predict(z.seed),b=same.predict(z.seed),c=observed.predict(z.seed),d=flat.predict(z.seed),e=a.events;
 assert.deepEqual(a.ids,c.ids);assert.deepEqual(a.waves,c.waves);assert.deepEqual(a.events,c.events);
 assert.equal(e.cross,probe.records.size);assert.equal(b.events.cross,0);
 assert.equal(1+e.same+e.cross+e.terminal,a.ids.length);
 assert.equal(z.history,e.cross);assert.equal(z.same,e.same);assert.equal(z.terminal,e.terminal);assert.equal(z.physical,a.ids.length);
 let laterEnough=0;for(const r of probe.records.values())if(r.full>=r.need)laterEnough++;
 const coreDiff=diff(core(a),core(b)),finalDiff=diff(a.ids,b.ids);
 const row={scene:sc,q:z.q,seed:z.seed,name:z.name,worker:digest,same:e.same,cross:e.cross,laterEnough,
   stillNeedsPast:e.cross-laterEnough,terminal:e.terminal,terminalStop:e.terminalStop,terminalWait:e.terminalWait,selected:a.ids.length,
   withoutHistory:b.ids.length,coreDiff,finalDiff,flatCoreDiff:diff(core(a),core(d)),flatFinalDiff:diff(a.ids,d.ids),
   ids:sha(a.ids),withoutIds:sha(b.ids),flatIds:sha(d.ids)};
 if(probe.target>=0){
   const r=probe.records.get(probe.target),h=probe.trace.at(-1);
   assert(r);const B=-h.gain*h.need/(1+h.need);
   const V=m=>B+h.gain*m/(1+m);
   row.example={scene:sc,q:z.q,name:z.name,seed:z.seed,receiver:probe.target,trace:probe.trace,B,fullTick:r.full,voltagePrefix:V(h.current+h.old),
   voltageFull:V(r.full+h.old),voltageNoPast:V(r.full),voltageDelayPastOne:V(r.full+h.rho*h.old),
   fires:core(a).includes(probe.target),firesWithoutHistory:core(b).includes(probe.target),selectedWithoutHistory:b.ids.includes(probe.target)};
   const options=Array.from(probe.records.entries()).filter(([j,r])=>r.full<r.need).sort(([i],[j])=>i-j);
   function clamp(j){
     control.j=j;probe.records.clear();probe.target=-1;probe.trace=[];
     const run=localNet.predict(z.seed);
     return {firedAt:spikeTime(run,j),selected:run.ids.includes(j),coreDiff:diff(core(a),core(run)),finalDiff:diff(a.ids,run.ids)}
   }
   row.example.localClamp=clamp(row.example.receiver);
   if(z.q===0){
     row.localTests=[];
     for(const [j,r] of options){
       const check=clamp(j);
       row.localTests.push({receiver:j,tick:r.t,fullTick:r.full,need:r.need,...check});
       if(row.positive||check.firedAt!==null||check.selected)continue;
       probe.records.clear();probe.target=j;probe.trace=[];
       const ref=observed.predict(z.seed);
       assert.deepEqual(ref.ids,a.ids);
       const last=probe.trace.at(-1);
       assert.equal(last.t,r.t);
       assert(last.old+r.full>=r.need&&r.full<r.need);
       row.positive={scene:sc,q:z.q,seed:z.seed,name:z.name,receiver:j,firedAt:spikeTime(a,j),fullTick:r.full,old:last.old,
          need:last.need,rho:last.rho,trace:probe.trace,localClamp:check};
     }
   }
 }
 console.log(JSON.stringify(row));
}
