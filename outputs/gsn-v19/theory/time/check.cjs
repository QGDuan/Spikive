'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const src=fs.readFileSync(path.resolve(__dirname,'../../../gsn-v14/ray/decode12.js'),'utf8')+'\nmodule.exports.testGate=makeTime12;';
const gates=[false,true].map(sync=>{
  const parts=['bias','confirm','up','bundle','radius'];
  if(sync)parts.push('sync');
  return require('../../code/gate19.cjs').patch(require('../../code/schedule.cjs').patch(src,parts,false),false,parts).testGate;
});
function test(sync,r,t,arrivals,prior=.75){
  const gate=gates[+sync]([-1,0,0,2,r],1,new Float32Array([r]));
  assert.equal(gate.required(.5,0),1);
  gate.begin();
  function wave(t,x){
    for(const current of x){
      const status=gate.push(0,t,.5,0,1,current);
      if(status)return status; // U18 marks the receiver done immediately
    }
    return sync?gate.flush(0):0;
  }
  if(prior)assert.equal(wave(1,[prior]),0);
  const status=wave(t,arrivals);
  gate.begin();
  assert.equal(wave(1,[.5]),0); // no history crosses a prompt boundary
  return status;
}
const prefix=[false,true].map(sync=>[[.5,1],[1,.5]].map(x=>test(sync,.75,2,x)));
assert.deepEqual(prefix,[[2,1],[1,1]]);
const gaps=[2,3].map(t=>test(true,.75,t,[.5]));
assert.deepEqual(gaps,[2,0]);
assert.equal(test(true,.75,1,[.75,.5],0),1); // merge two waves
const r=.5625, half=Math.sqrt(r);
for(let g=1;g<=8;g++){
  assert.equal(r**g,half**(2*g));
  for(let u=1;u<=64;u++)assert.equal(test(true,r,1+g,[u/64]),test(true,half,1+2*g,[u/64]));
}
const rescale=[test(true,r,2,[.625]),test(true,half,3,[.625]),test(true,r,3,[.625])];
assert.deepEqual(rescale,[2,2,0]);
// Negative inputs are outside the real gate's domain. This is a mathematical counterexample only.
const signed=[1.1,-.2],signedPrefix=signed[0]>=1,signedTotal=signed.reduce((a,b)=>a+b,0)>=1;
assert.equal(signedPrefix,true);assert.equal(signedTotal,false);
const eps=2**-54,D=.5-2**-53;
const roundoff=[[.5,eps,eps,D],[eps,eps,.5,D]].map(x=>test(true,.75,1,x,0));
assert.deepEqual(roundoff,[0,1]);
// Independent toy frontier harness using the production gate. No terminal readout.
function run(sync,first){
  const gate=gates[+sync]([-1,0,0,2,.75],3,new Float32Array(3).fill(.75));gate.begin();
  const done=new Set(),waves=[];
  let todo=first,t=0;
  while(todo.length){
    t++;
    const pending=new Set(),next=[];
    function fire(i){done.add(i);next.push(i)}
    for(const [j,w] of todo){
      if(done.has(j))continue;
      if(gate.push(j,t,.5,0,1,w))fire(j);
      else pending.add(j);
    }
    if(sync)for(const j of pending)if(gate.flush(j))fire(j);
    if(!next.length)break;
    waves.push(next);
    todo=next.filter(j=>j<2).map(j=>[2,.5]);
  }
  return waves;
}
const edges=[[0,.25],[1,1],[0,.75]];
const queue=[run(false,edges),run(true,edges)];
assert.deepEqual(queue,[[[1,0],[2]],[[0,1],[2]]]);
for(let a=0;a<3;a++)for(let b=0;b<3;b++)if(a!==b)
  for(const sync of [true,false])assert.deepEqual(run(sync,[edges[a],edges[b],edges[3-a-b]]).map(x=>x.sort()),[[0,1],[2]]);
console.log(JSON.stringify({prefix,gaps,rescale,signedPrefix,signedTotal,roundoff,queue,permutations:6,matchedGapsAndPulses:512},null,2));
