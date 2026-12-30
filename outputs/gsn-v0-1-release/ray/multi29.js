'use strict';
// W14 multi-prompt readout only. The W14 neuron equations and single-seed
// traversal stay untouched. A terminal cell counts as an arrival but cannot
// forward a spike. Never reuse a click response as an input to another click.
function predictMany29(net,rows){
 if(!Array.isArray(rows)||!rows.length||rows.length>32||
    rows.some(r=>!Number.isInteger(r.id)||r.id<0||r.id>=net.n||![0,1].includes(r.label))||
    new Set(rows.map(r=>r.id)).size!==rows.length||!rows.some(r=>r.label))
   throw Error('需要 1 至 32 个不同的有效提示，至少一个正点');
 if(rows.length===1)return net.predict(rows[0].id);
 const at=performance.now();
 // Signed minimum arrival. Distinct frontiers are independent. Retain the
 // winning positive arrival order, prefer firing over terminal on positive
 // ties. A negative at the same tick wins the conflict.
 const p=new Uint32Array(net.n),n=new Uint32Array(net.n);
 const terminal=new Uint8Array(net.n),firstSeen=[];
 let maxBeat=0,first,anchorMs=0,propagateMs=0;
 const events={},paths=[];
 for(const r of rows){
  const out=net.predict(r.id);
  if(!first)first=out;
  anchorMs+=out.anchorMs;propagateMs+=out.propagateMs;
  for(const [k,v] of Object.entries(out.events))if(k!=='decay')events[k]=k==='maxGap'?Math.max(events[k]||0,v):(events[k]||0)+v;
  paths.push({...r,size:out.ids.length,waves:out.waves,events:out.events,firstFired:r.label?out.ids.slice(1,Math.min(out.waves[1]||1,out.ids.length-out.events.terminal)):[],propagateMs:out.propagateMs,anchorMs:out.anchorMs});
  const times=r.label?p:n,core=out.ids.length-out.events.terminal;
  for(let b=0,i=0;b<out.waves.length;b++){
   const time=b+1;
   for(;i<out.waves[b];i++){
    const id=out.ids[i];
    if(!times[id]||time<times[id]){
     if(r.label){
      if(!times[id])firstSeen.push(id);
      terminal[id]=+(i>=core)
     }
     times[id]=time
    }else if(r.label&&time===times[id]&&i<core)terminal[id]=0
   }
  }
 }
 const wins=id=>!n[id]||p[id]<n[id];
 let count=0,pruned=0,terminalCount=0;
 for(const id of firstSeen){
  if(!wins(id)){pruned++;continue}
  count++;terminalCount+=terminal[id];maxBeat=Math.max(p[id],maxBeat)
 }
 const ids=new Int32Array(count),waves=new Array(maxBeat).fill(0);
 for(const id of firstSeen)if(wins(id))waves[p[id]-1]++;
 for(let t=1;t<maxBeat;t++)waves[t]+=waves[t-1];
 const cursor=[0,...waves];
 // Keep explicit positive seeds in input order, even when a later seed is
 // also a member of an earlier run.
 for(const r of rows)if(r.label)ids[cursor[0]++]=r.id;
 for(const id of firstSeen)if(p[id]>1&&wins(id))ids[cursor[p[id]-1]++]=id;
 events.decay=first.events.decay;
 return {ids,waves,anchorMs,propagateMs,events,paths,learned:true,seedThreshold:first.seedThreshold,twoThreshold:first.twoThreshold,
   merge:{method:'first-arrival, negative wins ties',positiveUnion:firstSeen.length,removed:pruned,terminals:terminalCount,
          ms:Math.max(0,performance.now()-at-anchorMs-propagateMs)}}
}
// Expose only the 12 kernel support directions for the neuron visualization.
// The harmonic projection itself still includes all non-coincident arcs.
function branch29(net,xyz,seed,out,rows,synapse){
 const d=net.d,fan=synapse(net,xyz,seed,out),first=d.row[seed],end=d.row[seed+1];
 const axes=[],strengths=[],weights=[],targets=[],effective=[];
 const emitted=new Set(),positives=new Set(rows.filter(p=>p.label).map(p=>p.id));
 let enabled=0;
 for(let i=first;i<end;i++)enabled+=+(!!(d.relay[i]&4095));
 for(let i=0;i<12;i++){
   const j=d.relay[first+i]>>>12,w=(d.relay[first+i]&4095)/4095;
   const [x,y,z,s]=fan.kernel[i];
   axes.push([x,y,z]);strengths.push(s);targets.push(j);weights.push(w);
   let dot=0;for(let l=0;l<32;l++)dot+=d.dictionary[seed*32+l]*d.dictionary[j*32+l];
   effective.push(w*(1+Math.max(-1,Math.min(1,dot)))/2)
 }
 const terminal=out.merge?0:out.events.terminal;
 // An accepted terminal is not a spiking cell. Exclude it even when the
 // first wave already happens to be the terminal readout.
 if(out.merge){
  for(const path of out.paths){
   if(path.label&&path.waves.length>1&&path.waves[1]<=path.size-path.events.terminal)
    for(const j of path.firstFired)emitted.add(j)
   delete path.firstFired
  }
 }else for(let i=1;i<Math.min(out.waves[1]||1,out.ids.length-terminal);i++)emitted.add(out.ids[i]);
 const survivors=new Set(out.ids.subarray(out.waves[0],out.waves[1]||out.waves[0]));
 fan.active=fan.target.map(j=>+(emitted.has(j)&&survivors.has(j)));
 return {...fan,mode:'W14',origin:seed,axes,strengths,targets,total_out:end-first,enabled,
   // Support-only arrays and full outgoing records have different lengths.
   outgoing:{weights:fan.weights,directions:fan.directions,active:fan.active,targets:fan.target},
   weights,effective,directions:axes.flat(),target:targets,active:targets.map(j=>+(emitted.has(j)&&survivors.has(j))),seeds:targets.map(j=>+positives.has(j))};
}
if(typeof module!=='undefined'&&module.exports)module.exports={predictMany29,branch29};
