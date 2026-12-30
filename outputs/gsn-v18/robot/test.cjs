'use strict';
const a=require('node:assert/strict'),c=require('./picker.node');
const camera=(x=0,y=0)=>new Float64Array([1,0,0,0,1,0,0,0,1,0,0,0,100,100,.5,.5,x,y]);
function stack(alpha,z,axis=.05){
 const xyz=[],axes=[];
 for(const v of z){xyz.push(0,0,v);axes.push(axis,0,0,0,axis,0)}
 return c.prepare(new Float32Array(xyz),new Float32Array(axes),new Uint8Array(alpha));
}
function hit(model,x=0,y=0){
 const trace=c.pick(model,camera(x,y),false),full=c.pick(model,camera(x,y),true);
 a.deepEqual(trace.slice(0,8),full.slice(0,8));return trace
}
const q=hit(stack([51,230],[1,2]));
a.equal(q[0],1);a(Math.abs(q[1]-.8*(230/255))<1e-7);
a.equal(hit(stack([230,51],[2,1]))[0],0);
a.equal(hit(stack([204,255],[1,2]))[0],0);
a.equal(hit(stack([255,63],[.1,3]))[0],1);
a.equal(hit(stack([0],[1]))[0],-1);
a.equal(hit(stack([255],[1]),80)[0],-1);
a.equal(hit(stack([126,126],[1,1]))[0],0);
a.equal(hit(stack([255],[1],1e-5),.45)[5],1);
a.equal(hit(stack([255],[1],1e-5),2.6)[0],-1);
a.throws(()=>c.prepare(new Uint8Array(123)));
a.throws(()=>c.pick(stack([255],[1]),new Float64Array([0]),false));
let r=173;
function rand(){r=(Math.imul(1664525,r)+1013904223)>>>0;return r/2**32}
const X=[],A=[],P=[];
for(let i=0;i<5000;i++){
 const theta=rand()*Math.PI,phi=rand()*Math.PI*.5;
 X.push(rand()-.5,rand()-.5,.05+2*rand());
 const x=rand()**3*.1,y=rand()**3*.08;
 A.push(Math.cos(theta)*x,Math.sin(theta)*x,0,-Math.sin(theta)*Math.cos(phi)*y,Math.cos(theta)*Math.cos(phi)*y,Math.sin(phi)*y);
 P.push(Math.floor(256*rand()));
}
const tree=c.prepare(new Float32Array(X),new Float32Array(A),new Uint8Array(P));
for(let j=0;j<200;j++)hit(tree,140*rand()-70,140*rand()-70);
console.log('Analytic occlusion, visibility, order, near-plane, low-pass, malformed-input checks passed. 200 random subpixel rays agree with full traversal.');
