'use strict';
// Rebuild the receiver's sufficient statistics from separate impulses.
// A code 1 sender stands for the original click, another code 1 sender
// stands for an upstream relay, code 2 denotes the receiver's address.
const {build}=require('../code/pulse20.cjs');
const fs=require('fs'), assert=require('assert');
const rows=JSON.parse(fs.readFileSync(0,'utf8'));
let stats={events:0,fires:0,hard:0,cross:0,wait:0}, invariance=0;
function simulate(x,cell,b,c,gap=1,order=[0,1,2]){
  const soma=[0,0,b.soma[cell]*c];
  const model={wb:{b:b.b.map(v=>v*c),w:b.w.map(v=>v*c),soma}};
  const evidence=Array(9).fill(0); evidence[5]=x[9]*255; evidence[7]=x[10]*255;
  const weights=[x[4]*c-x[11],0,0,x[5]*c,1];
  const gate=build({weights,n:4,K:3,evidence,parts:['wb'],model,memory14:[1,1,1,1],codes:[1,2,2,1]});
  gate.begin(0,(x[6]+1)/2,x[7]);
  for(const t of [0,gap]) for(const s of order){
    const v=x[(t===0?16:13)+s];
    if(gate.push(1,t,x[12],x[8],1,v,x[11],0,[0,2,3][s])===-1)return -1;
  }
  return gate.flush(1);
}
for(const [key,trace] of Object.entries(rows)){
  const b=require('../models/'+key+'.json').params.wbCheck;
  for(const [x,a,fire,stop]of trace){
    const r=simulate(x,a,b,1);
    assert.strictEqual(r>0,fire);assert.strictEqual(r<0,stop);
    for(const c of [.5,1,2]){
      assert.strictEqual(simulate(x,a,b,c,1,[2,0,1]),r);
      invariance++;
    }
    stats.events++;stats.fires+=(r>0);stats.cross+=(r===2);
    stats.wait+=(r===0);stats.hard+=(r<0);
  }
}
console.log(JSON.stringify({groups:Object.keys(rows).length,...stats,invariance}));

