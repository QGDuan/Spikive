'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const dir = path.resolve(__dirname, '../outputs/spikive-w14-budget/code');
const {receiver14} = require('../outputs/gsn-v02-budget-release/ray/worker29.js');
const {resolve,versions,rounds} = require('../outputs/spikive-w14-budget/code/budget14.js');
function cell(w) {
  const f = new Float64Array(13*32);
  f[0]=1;
  for(let i=1;i<=12;i++) f[i*32+1]=1;
  return receiver14(w,f,Uint32Array.from({length:12},(_,i)=>i+1));
}
test('the shipped worker includes the reviewed receiver',()=>{
  const s=fs.readFileSync(path.resolve(dir,'../../gsn-v02-budget-release/ray/worker29.js'),'utf8');
  assert.ok(s.includes(fs.readFileSync(path.join(dir,'receiver.js'),'utf8').trim()));
});
test('zero residual returns the original conductance, a learned residual preserves endpoints',()=>{
  const w=new Float64Array(48),c=cell(w);
  c.read(0);
  assert.equal(c.feedback(2,0,0),0);
  assert.equal(c.conductance(.6,.5),.3);
  w[5]=2;
  assert.equal(c.conductance(0,1),0);
  assert.equal(c.conductance(1,1),1);
  assert.ok(c.conductance(.6,.5)>.3);
});
test('local attention is normalized and supplies the predicted context only',()=>{
  const w=new Float64Array(48);
  w[10]=1;w[40]=1;
  const c=cell(w);
  c.read(0);
  assert.ok(Math.abs(c.weights.reduce((a,b)=>a+b)-1)<1e-12);
  assert.ok(Math.abs(c.feedback(1,0,0)-Math.tanh(12/(Math.E+12)))<1e-12);
  w[10]=0;
  assert.equal(c.feedback(1,0,0),0);
});
test('version, graph and step record must agree',()=>{
  assert.deepEqual(versions,['v0.0','v0.1','v0.2','v0.3']);
  assert.deepEqual(rounds,['matched']);
  const d={steps:19,graphs:{w14:{packed:11},clean:{packed:12}},rounds:{'matched':{'v0.3':{packed:3,bindings:{w14:'verified'}}}}};
  const v=resolve(d,'v0.3','matched','w14');
  assert.deepEqual([v.fit,v.epoch,v.sha,v.packed],[19,0,'verified',14]);
  for(const args of [['v0.3','matched','clean'],['v0.1','matched','w14'],['v0.3','3000','w14']])
    assert.throws(()=>resolve(d,...args));
});

test('four receiver slots map to the original packet tags and reject unknown versions',()=>{
  for(const [i,version] of versions.entries()){
    const pair={packed:3,bindings:{w14:'original',clean:'clean'}};
    const scene={steps:22,graphs:{w14:{packed:11},clean:{packed:13}},rounds:{matched:{[version]:pair}}};
    for(const [basis,digest] of Object.entries(pair.bindings)){
      const cfg=resolve(scene,version,'matched',basis);
      assert.equal(cfg.ordinal,[0,1,3,6][i]);assert.equal(cfg.sha,digest);
      assert.equal(cfg.param,pair);assert.equal(cfg.fit,22);
    }
    assert.throws(()=>resolve(scene,'unregistered','matched','w14'));
    assert.throws(()=>resolve(scene,version,'matched','other'));
  }
});
