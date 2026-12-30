'use strict';
// Algebraic invariants for an intercept that only moves the threshold.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {patch}=require('./adapter.cjs');
const src=fs.readFileSync(path.resolve(__dirname,'../../gsn-v14/ray/decode12.js'),'utf8');
function get(s){return new Function('module',s+'\nreturn makeTime12;')({exports:{}})}
const base=get(src),next=get(patch(src));
const state=new Float32Array([.5,.5,.5,.5]);
const w=[-2,4,.25,3,.5],a=base(w,4,state),b=next(w,4,state);
let n=0;
for(let m=0;m<=64;m++)for(let h=-1;h<=1;h+=.25){
 const p=m/64;
 for(let d=-128;d<128;d++){
   const delta=d/32,u=w[0]+w[1]*(2*p-1)+w[2]*h+delta;
   const r=b.required(p,h,delta);
   assert.equal(a.required(p,h),b.required(p,h));
   assert.equal(r<0,u+w[3]<=0);
   assert.equal(r===0,u>=0);
   if(r>0)assert(Math.abs(u+w[3]*r/(1+r))<1e-12);
   if(d<127){const x=b.required(p,h,(d+1)/32);assert(r<0 || x>=0 && x<=r)}
   n++;
 }
}
b.begin();
// Exactly blocked at an upper bound of zero. A positive offset admits finite current.
assert.equal(b.push(0,1,.375,0,1,1,0),-1);
assert.equal(b.push(1,1,.375,0,1,1,1.5),1);
assert.equal(b.push(2,1,.375,0,1,1,1.25),0);
assert.equal(b.push(2,2,.375,0,1,1,0),2);
assert.equal(b.stats().cross,1);assert.equal(b.stats().same,1);assert.equal(b.stats().stop,1);
console.log(n,'bias cases passed');
