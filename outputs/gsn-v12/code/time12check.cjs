'use strict';
// Check both proxy snapshots and the first-passage event recurrence.
const {makeTime12}=require('./time12.js');
const fs=require('node:fs'),assert=require('node:assert/strict');
const manifest=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const block=fs.readFileSync(0);
const data=new Float64Array(block.buffer,block.byteOffset,block.byteLength/8);
const stride=13,n=data.length/stride;
assert.equal(n,manifest.valid);
const [b,u,v,g,decay]=manifest.w;
const summary={events:0,checked:0,queries:n};
for(const [idx,mode]of ['learned','same','flat','posterior'].entries()){
 const gate=makeTime12(manifest.w,n,mode);
 const rho=mode==='flat'?1:mode==='same'?0:decay;
 const seen=[0,0,0,0];
 for(let pass=0;pass<2;pass++){
  gate.begin();
  for(let q=0;q<n;q++){
   const j=pass?n-1-q:q,ptr=q*stride;
   const p=data[ptr],cs=data[ptr+1];
   assert(gate.first(j));
   const a=b+u*(2*p-1)+v*cs;
   const agg=[0,0,0,0,0,0,0];
   let previous=0;
   for(let t=1;t<=6;t++)previous+=data[ptr+2+t]*Math.pow(rho,t);
   const state=gate.score(p,cs,data[ptr+2],previous);
   assert.equal(state,data[ptr+9+idx]);summary.checked++;
   let status=0;
   for(let k=6;k>=0&&status===0;k--){
    let m=data[ptr+2+k];if(m<=0)continue;
    const count=Math.ceil(m/.75);
    for(let i=0;i<count&&!status;i++){
     // Change the edge cosine and SH amplitude with the pass, conserving m.
     const sh=(pass?.80:.95),ce=2*m/count/sh-1;
     agg[k]+=sh*(1+ce)*.5;
     status=gate.push(j,7-k,gate.first(j)?p:0,gate.first(j)?cs:0,ce,sh);
     const z=mass=>a+g*mass/(1+mass);
     let active=agg[k];
     for(let l=k+1;l<=6;l++)active+=agg[l]*Math.pow(rho,l-k);
     const ref=mode==='posterior'?(p>=.5?1:-1):
       a+g<=0?-1:z(agg[k])>=0?1:z(active)>=0?2:0;
     assert.equal(status,ref);summary.events++;
    }
   }
   assert(!gate.first(j));seen[status+1]++;
  }
  const s=gate.stats();
  assert.equal(s.touched,n);assert.equal(s.cross+s.same+s.stop+s.wait,n);
  if(mode==='same'||mode==='posterior')assert.equal(s.cross,0);
 }
 summary[mode]=seen;
}
process.stdout.write(JSON.stringify(summary))
