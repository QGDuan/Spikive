'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
const fs=require('node:fs'),p=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const lib=require('./layers.node');
const O=p.resolve(__dirname,'../..'),folder=(_spData+'/spikive-v31');
const sha=buf=>crypto.createHash('sha256').update(buf).digest('hex');
function load(scene,arm='final'){
 if(!/^[a-zA-Z_0-9]+$/.test(scene))throw Error('invalid scene');
 const src=scene.startsWith('d_')&&arm!=='old'?folder+'/'+arm:O+'/gsn-v35/current';
 const path=p.join(src,scene,'sam2'),m=JSON.parse(fs.readFileSync(path+'.json'));
 const b=fs.readFileSync(path+'.ply'),counts=fs.readFileSync(p.join(__dirname,scene+'.u8'));
 assert.equal(m.ply_sha,sha(b));assert.equal(counts.length,m.n);
 assert.equal(b.length,m.n*440+m.header);
 return {tree:lib.prepare(b.subarray(m.header)),scene,counts,n:m.n,sha:m.ply_sha};
}
const frame=c=>Float64Array.from([...c.R,...c.T,...c.K,c.x,c.y]);
function trace(g,c,brute=false){
 const arr=lib.layers(g.tree,frame(c),brute),a=[];
 for(let i=0;i<arr.length;i+=7){
  const [id,w,t,z,dz,offset,filter]=arr.subarray(i,i+7);
  a.push({id,w,t,z,dz,offset,filter,obs:g.counts[id]});
 }
 return a;
}
// Each ray has a unique clicked pixel. Integrate over the aperture only to estimate
// depth reliability. The selected neuron must have nonzero contribution to the centre.
function resolve(g,c,verify=false){
 const a=trace(g,c);
 if(verify)assert.deepEqual(a,trace(g,c,true));
 if(!a.length)return {id:-1,peak:-1};
 const best=(list,f)=>list.reduce((x,y)=>f(y)>f(x)?y:x);
 const peak=best(a,h=>h.w),f=Math.sqrt(c.K[0]*c.K[1]);
 const rays=[a,...[[.5,0],[-.5,0],[0,.5],[0,-.5]].map(([x,y])=>trace(g,{...c,x:c.x+x,y:c.y+y}))];
 const taps=rays.flatMap((hits,i)=>hits.map(h=>({...h,prob:(i?.125:.5)*h.w})));
 const quantile=q=>{
  let sum=taps.reduce((v,h)=>v+h.prob,0)*q;
  for(const h of taps.slice().sort((x,y)=>x.t-y.t)){sum-=h.prob;if(sum<=0)return h.t}
  return taps[taps.length-1].t;
 };
 const t0=quantile(.5);
 // A log-depth kernel calibrated by the transverse pixel footprint. A tilted
 // splat intersecting far from its own 3D centre is a weak cross-view anchor.
 for(const h of a){
  const dz=h.z-h.t;
  h.consensus=taps.reduce((acc,k)=>acc+k.prob/(1+((k.t-h.t)/(Math.hypot(k.dz,h.dz,2*h.t/f)))**2),0);
  h.project=1/Math.hypot(1,h.offset,dz*f/h.t);
  h.median=1/Math.hypot(1,(h.z-t0)*f/t0,h.offset);
  h.precision=Math.sqrt(h.obs/(h.obs+1));
  h.response=h.w*h.precision;
  h.score=h.w*h.project*Math.sqrt(h.median)*h.precision;
 }
 const chosen=best(a,h=>h.score);
 const out=chosen.score>0?chosen:peak;
 const max=k=>best(a,k).id;
 const scores={peak:peak.id,observed:max(h=>h.response),depth:max(h=>h.w*h.consensus),
  center:max(h=>h.project*h.w),median:max(h=>h.median*Math.sqrt(h.w)),
  support:max(h=>h.w*h.precision*h.project*h.project),chosen:out.id};
 return {id:out.id,peak:peak.id,scores,n:a.length,obs:out.obs,w:out.w,prior:peak.obs,priorW:peak.w,t:out.t,z:out.z,offset:out.offset,median:t0,peakZ:peak.z,peakOffset:peak.offset};
}
module.exports={load,resolve,trace};
if(require.main===module){
 const {scene,rays,arm,verify}=JSON.parse(fs.readFileSync(0));
 const t=performance.now(),g=load(scene,arm),loaded=performance.now();
 const picks=rays.map((c,i)=>{const start=performance.now(),v=resolve(g,c,verify&&i===0);return {...v,ms:performance.now()-start}});
 process.stdout.write(JSON.stringify({scene,sha:g.sha,picks,build:loaded-t}));
}

