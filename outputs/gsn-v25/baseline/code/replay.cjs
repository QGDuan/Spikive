'use strict';
// Instrument a private in-memory copy. net.predict, wavefront order and coefficients are unchanged.
const fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict'),path=require('node:path');
const dir=process.argv[2],cfg=JSON.parse(fs.readFileSync(dir+'/job.json','utf8')),n=cfg.n;
const sha=x=>crypto.createHash('sha256').update(x).digest('hex');
function read(k,T) {const x=fs.readFileSync(dir+'/'+k);assert.equal(sha(x),cfg.sha[k]);return new T(x.buffer.slice(x.byteOffset,x.byteOffset+x.byteLength))}
const f=read('f',Float32Array),xyz=read('x',Float32Array),adj=read('adj',Uint32Array),
      codes=read('codes',Uint16Array), W=read('W',Uint8Array),cohort=read('cohort',Uint8Array);
const valid=new Uint8Array(n),legacy=[],original=[];
for(let i=0;i<n;i++) {
 let w=0;for(let k=0;k<32;k++)w+=f[32*i+k]**2;
 if(w>0){let l=1/Math.sqrt(w);for(let k=0;k<32;k++)f[32*i+k]*=l;valid[i]=1}
 if(cohort[i]>0){assert(valid[i]);legacy.push(i)}
 else if(valid[i]) original.push(i)
}
const name=cfg.arm,baseKernel=cfg.lock_pairs,src=fs.readFileSync(cfg.core,'utf8');
assert.equal(sha(src),cfg.core_sha);
const root={exports:{}},probe={enabled:false,watch:new Uint8Array(n),inbound:new Array(n)};
const index='const events=gate.stats();';
assert.equal(src.split(index).length,2);
const split='if(state<0){done[j]=epoch;';
assert.equal(src.split(split).length,2);
const instrumented=src.replace(index,index+'__audit.timeline={total:num14,readout:readout14,fired:coreEpoch14,done,epoch};')
    .replace(split,'if(__audit.enabled && __audit.watch[j])__audit.record(id,j,t,state,cached[j],w/4095,cs,k);'+split);
new Function('module','__audit','require',instrumented)(root,probe,require);
const net=root.exports.makePure11({n,xyz,adj,codes,W,weights:cfg.w,read14:cfg.terminal},f);
net.finish();
const {row,local}=net.d;
if(cfg.countercheck) {
 const result=[];
 for (const q of cfg.countercheck){
   const {seed,target}=q, pulses=[];
   if(target!==undefined) {
      probe.watch[target]=1;
      probe.record=(i,j,t,state,p,w,cs,k)=>pulses.push({i,t,state,p,
         amp:w*arc(i,j),seed_similarity:2*arc(seed,j)-1,ring:+(codes[i]&&k===row[i+1]-1)});
      probe.enabled=true
   }
   const a=net.predict(seed),e=a.events||{},m=probe.timeline;probe.enabled=false;
   const touched=new Uint8Array(Math.ceil(n/8)),fired=touched.slice();
   if(seed>=0){
      touched[seed>>3]|=128>>(seed&7);
      for(let k=0;k<m.total;k++){const j=m.readout[k];touched[j>>3]|=128>>(j&7)}
      for(let k=0;k<a.ids.length-e.terminal;k++){const j=a.ids[k];fired[j>>3]|=128>>(j&7)}
   }
   const record={q:q.q,seed,ids:sha(a.ids),n:a.ids.length,ev:e,waves:a.waves,
       touched:sha(touched),fired:sha(fired)};
   if(target!==undefined){
     assert.notEqual(seed,target);probe.watch[target]=0;
     const term=a.ids.subarray(a.ids.length-e.terminal).includes(target);
     record.response={target,active:+(m.fired[target]===m.epoch),terminal:+term,pulses}
   }
   result.push(record)
 }
 fs.writeFileSync(dir+'/out.json',JSON.stringify(result));
 process.exit(0)
}
const reach=new Uint8Array(n),fan=new Uint32Array(n),inbound=new Uint32Array(n),
      fromOld=new Uint32Array(n),toOld=new Uint32Array(n),
      lockedSource=new Int32Array(n).fill(-1), strongest=new Float64Array(n),
      localSource=new Uint8Array(n), sourceDir=new Int8Array(n).fill(-1);
const names=['last_mile','stranded'];
for(const j of original)reach[j]=1;
function arc(i,j){
 let s=0;
 for(let k=0;k<32;k++)s+=f[i*32+k]*f[j*32+k];
 return .5*(1+Math.min(1,Math.max(-1,s)));
}
for(let i=0;i<n;i++){
 if(!valid[i])continue;
 for(let k=row[i];k<row[i+1];k++) {
   const b=local[k],j=b>>>12;
   if(!(b&4095)||i===j||!valid[j]||!(cohort[i]||cohort[j]))continue;
   const affinity=arc(i,j);
   if(!affinity)continue;
   inbound[j]++;fan[i]++;
   const ring=(codes[i]&&k===row[i+1]-1);
   if(!ring)localSource[j]=1;
   if(baseKernel&&cohort[j]){
      assert(!ring);
      const amp=(b&4095)/4095*affinity, prev=lockedSource[j];
      if(prev<0||(+!cohort[i])>(+!cohort[prev])||(!cohort[i]===!cohort[prev]&&amp>strongest[j])){
         strongest[j]=amp;lockedSource[j]=i;sourceDir[j]=+(k>=row[i]+12)
      }
   }
   if(!cohort[i])fromOld[j]++;
   if(!cohort[j])toOld[i]++;
 }
}
// Paths through any number of valid supported graph edges, even if a receiver would not be able to fire.
const fifo=[];for(const i of legacy)if(fromOld[i]){reach[i]=1;fifo.push(i)}
for(let t=0;t<fifo.length;t++){
 const i=fifo[t];
 for(let k=row[i];k<row[i+1];k++){
   const b=local[k],j=b>>>12;
   if(!(b&4095)||reach[j]||!cohort[j]||!arc(i,j))continue;
   reach[j]=1;fifo.push(j)
 }
}
const structural=[];
for(let g=1;g<=2;g++){
 const subset=legacy.filter(i=>cohort[i]===g),count=f=>subset.filter(f).length;
 structural.push({group:names[g-1],n:subset.length,assigned:count(i=>codes[i]>0),incoming:count(i=>inbound[i]>0),
    local_inbound:count(i=>localSource[i]),ring_only:count(i=>!localSource[i]&&inbound[i]>0),outgoing:count(i=>fan[i]>0),from_prior_coded:count(i=>fromOld[i]>0),to_prior_coded:count(i=>toOld[i]>0),
    relaxed_reach:count(i=>reach[i]>0)})
}
function report(q,expectOld){
 const a=net.predict(q.seed);
 if(expectOld){assert.equal(sha(a.ids),q.ids);assert.deepEqual(a.events||{},q.events);if(q.seed>=0)assert.deepEqual(a.waves,q.waves)}
 if(q.seed<0) return {q:q.q,seed:q.seed,selected:0,core:0,focus:0,stop:0,fired:0,wait:0,terminal:0,legacy_touched:0,legacy_stop:0,legacy_fired:0,legacy_wait:0,legacy_terminal:0};
 const m=probe.timeline,e=a.events,total=a.ids.length;
 assert.equal(e.touched,m.total);
 const core=1+e.same+e.cross;
 assert.equal(core+e.terminal,total);
 let hit=0,stop=0,fired=0,wait=0,term=0,zero=0,legacy_stop=0,legacy_fired=0,legacy_terminal=0;
 for(let k=0;k<m.total;k++){
   const j=m.readout[k];if(!cohort[j])continue;
   zero++;exposed[j]=1;
   if(m.fired[j]===m.epoch){relayed[j]=1;legacy_fired++}else if(m.done[j]===m.epoch)legacy_stop++;
   if(cohort[j]!==2)continue;
   hit++;
   if(m.fired[j]===m.epoch)fired++;
   else if(m.done[j]===m.epoch)stop++;
   else wait++
 }
 for(let k=core;k<total;k++){
   const j=a.ids[k];if(cohort[j]){included[j]=1;legacy_terminal++}
   if(cohort[j]===2)term++
 }
 assert.equal(stop+fired+wait,hit);
 return {q:q.q,seed:q.seed,selected:total,core,touched:e.touched,focus:hit,stop,fired,wait,terminal:term,legacy_touched:zero,
  legacy_stop,legacy_fired,legacy_terminal,legacy_wait:zero-legacy_stop-legacy_fired,seed_group:cohort[q.seed],seed_code:codes[q.seed],ids:sha(a.ids)};
}
const exposed=new Uint8Array(n),included=new Uint8Array(n),relayed=new Uint8Array(n);
const results=[];
for(const {set,queries,expect} of cfg.cases) {
 exposed.fill(0);included.fill(0);relayed.fill(0);
 const rows=queries.map(q=>report(q,expect));
 const groupSummary=[];
 for(let g=1;g<=2;g++){
  const subset=legacy.filter(i=>cohort[i]===g);
  groupSummary.push({group:names[g-1],distinct_touched:subset.filter(i=>exposed[i]).length,
     distinct_fired:subset.filter(i=>relayed[i]).length,distinct_terminal:subset.filter(i=>included[i]).length})
 }
 results.push({set,groupSummary,rows})
}
// Controlled 3D interventions, separate from any camera-based IoU cohorts.
const locked=(baseKernel)?legacy.map(j=>[j,cohort[j],lockedSource[j],+(lockedSource[j]>=0&&!cohort[lockedSource[j]]),strongest[j],sourceDir[j]]):cfg.pairs;
assert.equal(locked.length,legacy.length);
const matched=[],pending=new Map();
for(const [j,group,seed,anchor,amp,dir] of locked) {
  assert.equal(j,legacy[matched.length]);assert.equal(group,cohort[j]);
  const x={j,group,seed,anchor,amp,dir,new_code:codes[j],has_inbound:+(inbound[j]>0),local:+!!localSource[j],from_old:+(fromOld[j]>0),
       first:0,first_sender:-1,state:null,support:null,first_amp:null,first_arc:null,fired:0,mechanism:null,terminal:0};
  matched.push(x);
  if(seed<0){if(baseKernel)assert.equal(inbound[j],0);continue}
  assert.notEqual(seed,j);assert(valid[seed]);assert.equal(anchor,+!cohort[seed]);
  x.direct=0;x.newDir=-1;x.ring=0;x.link='removed';
  for(let k=row[seed];k<row[seed+1];k++){
    const b=local[k];
    if((b>>>12)!==j)continue;
    const distal=codes[seed]&&k===row[seed+1]-1;
    const positive=!!(b&4095)&&!!arc(seed,j);
    if(distal){x.ring=+positive;continue}
    x.newDir=+(k>=row[seed]+12);
    x.direct=+positive;
    x.link=!positive?'silent':x.newDir===x.dir?'same':'reversed';
  }
  if(baseKernel)assert.equal(x.link,'same');
  if(!pending.has(seed))pending.set(seed,[]);
  pending.get(seed).push(x)
}
// Secondary witness. For each repaired address, start at the immediately
// preceding pre-existing anchor in that address's circular storage order.
// Never stimulate the target itself. F24 has no such address for these cells.
const witness=[];
if(!baseKernel){
  const K=Math.sqrt(W.length),prev=new Int32Array(K).fill(-1);
  const skips=new Uint32Array(K);
  for(let i=0;i<n;i++){
     if(valid[i]&&!cohort[i])prev[codes[i]]=i;

  }
  for(let i=0;i<n;i++){
     if(!valid[i])continue;
     const c=codes[i];
     if(!cohort[i]){skips[c]=0;continue}
     const seed=prev[c];
     assert(c>0);assert(seed>=0);assert.equal(codes[seed],c);assert.equal(cohort[seed],0);
     skips[c]++;
  }
  // Include the suffix before the wrap-around anchor.
  let m=0;
  for(let i=0;i<n;i++){
     if(!valid[i])continue;
     const c=codes[i];
     if(!cohort[i]){prev[c]=i;skips[c]=0;continue}
     const seed=prev[c],ref=matched[m++];
     assert.equal(i,ref.j);assert(seed!==i);assert(valid[seed]);
     const x=(ref.seed===seed)?ref:{...ref,seed,anchor:1,amp:null,dir:null};
     if(x!==ref){if(!pending.has(seed))pending.set(seed,[]);pending.get(seed).push(x)}
     const hops=++skips[c];
     witness.push({x,hops,oldNoLink:+(ref.seed<0)})
  }
}
probe.record=(i,j,t,state,p,w,cs,k)=>{
  const x=probe.inbound[j];
  if(!x.first) {
     x.first=t;x.first_sender=i;x.state=state;x.support=p;
     x.first_amp=w*(1+cs)*.5;
     x.first_arc=(codes[i]&&k===row[i+1]-1)?2:+(k>=row[i]+12);
  }
  if(state>0){x.fired=t;x.mechanism=state}
};
function predict(seed){
 const seen=pending.get(seed);
 if(!seen)return net.predict(seed);
 for(const x of seen){probe.watch[x.j]=1;probe.inbound[x.j]=x}
 probe.enabled=true;const a=net.predict(seed);probe.enabled=false;
 for(let k=a.ids.length-a.events.terminal;k<a.ids.length;k++){
   const j=a.ids[k];if(probe.watch[j])probe.inbound[j].terminal=1
 }
 for(const x of seen){
   const j=x.j,m=probe.timeline;
   probe.watch[j]=0;probe.inbound[j]=null;
   assert.equal(x.fired>0,m.fired[j]===m.epoch);
   assert.equal(x.state<0,m.done[j]===m.epoch&&m.fired[j]!==m.epoch);
   if(baseKernel){
      assert.equal(x.first,1);assert.equal(x.first_sender,seed);
      assert.equal(x.state,-1);assert.equal(x.fired,0);
      assert(Math.abs(x.first_amp-x.amp)<1e-10);
      assert(x.support<=.25)
   }
 }
 pending.delete(seed);
 return a
}
function testSeeds(targets,g) {
 let fired=0,term=0,max=0,nonempty=0,hard=0,total=0,touched=0,noinput=0,
     fanned=0,changed=0;
 const rows=[];
 for (const i of targets){
   const a=predict(i),e=a.events;
   assert.equal(a.ids[0],i);assert.equal(1+e.same+e.cross+e.terminal,a.ids.length)
   const extra=e.same+e.cross;
   if(baseKernel){assert.equal(codes[i],0);assert.equal(extra,0);assert.equal(e.stop+e.terminalStop,e.touched)}
   rows.push({seed:i,code:codes[i],touched:e.touched,hard:e.stop+e.terminalStop,fired:extra,added_terminal:e.terminal,selected:a.ids.length,
      core_ratio:(1+extra)/n})
   fired+=extra;term+=e.terminal;max=Math.max(max,extra);
   nonempty+=+(extra>0);hard+=e.stop+e.terminalStop;total++;touched+=e.touched;noinput+=+(e.touched===0);
   fanned+=+(fan[i]>0);changed+=+(a.ids.length>1);
 }
 return {group:names[g-1],fired,term,max,nonempty,hard,total,touched,noinput,fanned,changed,rows}
}
const trials=[];
for(let g=1;g<=2;g++){
 const ids=legacy.filter(i=>cohort[i]===g),limit=cfg.limit;
 const targets=(!limit||ids.length<=limit)?ids:Array.from({length:limit},(_,a)=>ids[Math.floor((a+.5)*ids.length/limit)]);
 trials.push(testSeeds(targets,g))
}
for(const seed of pending.keys())predict(seed);
assert.equal(pending.size,0);
for(const x of matched)if(x.seed>=0)assert.equal(x.first===1,!!(x.direct||x.ring));
const anchored=witness.map(({x,hops,oldNoLink})=>({j:x.j,group:x.group,seed:x.seed,hops,oldNoLink,first:x.first,first_arc:x.first_arc,first_sender:x.first_sender,
    state:x.state,support:x.support,fired:x.fired,mechanism:x.mechanism,terminal:x.terminal}));
const audit={tag:cfg.tag,arm:name,structural,results,trials,matched,locked,anchored};
fs.writeFileSync(dir+'/out.json',JSON.stringify(audit));
