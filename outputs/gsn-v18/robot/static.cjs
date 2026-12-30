'use strict';
// Headless inference. A geometry picker cannot read the reference-camera raster.
// The runtime has no access to annotations, historical scores or previous selections.
const fs=require('node:fs'),p=require('node:path'),a=require('node:assert/strict'),z=require('node:zlib');
const {context,field,boot,lib,sha}=require('./webfield.cjs');
const native=require('./picker.node');
const ray=p.resolve(__dirname,'../ray');
const {GSNClassifier18}=require(ray+'/inference18.js');
const heads=JSON.parse(fs.readFileSync(ray+'/heads18.js','utf8').trim().slice('const Heads18='.length,-1));
const teachers=['sam1','sam2','dinov3','radio'];
const tick=()=>performance.now();
function weights(rec){
 const packed=Buffer.concat(rec.parts.map(f=>fs.readFileSync(p.join(ray,f))));
 a.equal(sha(packed),rec.sha);const b=z.inflateSync(packed);a.equal(b.length,rec.raw);
 return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)
}
function tableFor(scene,teacher,n,source){
 const path=p.resolve(__dirname,'../../gsn-v14/ply',scene,teacher);
 const m=JSON.parse(fs.readFileSync(path+'.json','utf8'));
 a.equal(m.scene,scene);a.equal(m.teacher,teacher);a.equal(m.n,n);a.equal(m.feature_sha,source);
 const ply=fs.readFileSync(path+'.ply');a.equal(sha(ply),m.ply_sha);a.equal(ply.length,m.header+n*440);
 const fields=Array.from(ply.toString('ascii',0,m.header).matchAll(/^property float (\S+)/gm),m=>m[1]);
 a.equal(fields.length,110);a.deepEqual(fields.slice(54,61),['opacity','scale_0','scale_1','rot_0','rot_1','rot_2','rot_3']);
 return {tree:native.prepare(ply.subarray(m.header)),geometry:m.ply_sha}
}
const vec=(v,n)=>{if(!v||v.length!==n||!Array.from(v).every(Number.isFinite))throw Error('invalid vector');return v};
const dot=(v,w)=>v[0]*w[0]+v[1]*w[1]+v[2]*w[2];
const cross=(v,w)=>[v[1]*w[2]-v[2]*w[1],v[2]*w[0]-v[0]*w[2],v[0]*w[1]-v[1]*w[0]];
const unit=v=>{let r=Math.hypot(...v);if(!(r>1e-12&&Number.isFinite(r)))throw Error('degenerate ray basis');return Array.from(v,x=>x/r)};
function cameraOf(q,registry,reference){
 if(!q||typeof q!=='object')throw Error('expected camera or ray');
 if('view'in q){
   const c=registry.get(q.view);
   if(!c||!Number.isFinite(q.x)||!Number.isFinite(q.y)||q.x<0||q.y<0||q.x>=c.size[0]||q.y>=c.size[1])throw Error('pixel outside camera');
   if(reference&&(!Number.isInteger(q.x)||!Number.isInteger(q.y)))throw Error('integer pixel required');
   return c
 }
 if(reference)throw Error('fixed ID reference does not support a new pose');
 if('origin'in q){
   const o=vec(q.origin,3),f=unit(vec(q.direction,3)),up=unit(vec(q.up,3));
   const r=unit(cross(f,up)),d=cross(f,r);
   if(!(q.fx>0&&q.fy>0&&Number.isFinite(q.fx)&&Number.isFinite(q.fy)))throw Error('explicit focal lengths required');
   return {R:[...r,...d,...f],T:[-dot(r,o),-dot(d,o),-dot(f,o)],K:[q.fx,q.fy,.5,.5]}
 }
 const R=Array.from(vec(q.R,9)),T=vec(q.T,3),K=vec(q.K,4);
 const r=R.slice(0,3),d=R.slice(3,6),f=R.slice(6);
 if(!(K[0]>0&&K[1]>0&&Number.isFinite(q.x)&&Number.isFinite(q.y)))throw Error('invalid calibration');
 if([r,d,f].some(v=>Math.abs(dot(v,v)-1)>1e-4)||Math.abs(dot(r,d))>1e-4||Math.abs(dot(d,f))>1e-4||Math.abs(dot(r,f))>1e-4||dot(cross(r,d),f)<.9999)throw Error('expected world-to-camera SO(3)');
 return {R,T,K}
}
function pixelRay(q,registry,reference=false){
 const c=cameraOf(q,registry,reference),x='origin'in q?0:q.x,y='origin'in q?0:q.y;
 if('origin'in q&&('view'in q||'R'in q))throw Error('ambiguous ray input');
 const frame=Float64Array.from([...c.R,...c.T,...c.K,x,y]);
 const origin=[],direction=[],u=(x+.5-c.K[2])/c.K[0],v=(y+.5-c.K[3])/c.K[1];
 for(let i=0;i<3;i++){
   origin.push(-(c.R[i]*c.T[0]+c.R[3+i]*c.T[1]+c.R[6+i]*c.T[2]));
   direction.push(c.R[i]*u+c.R[3+i]*v+c.R[6+i])
 }
 return {frame,origin,direction:unit(direction),camera:c,x,y}
}
function picker(scene,teacher,mode,model,picks,n,source){
 const reference=mode==='reference';
 const registry=new Map(boot.catalog[scene].map(c=>[c.view,c]));
 let geometry,tree,lookup;
 if(reference){lookup=picks;geometry='registered-pixel-id'}
 else if(mode==='source')({tree,geometry}=tableFor(scene,teacher,n,source));
 else if(mode==='web'){tree=native.prepare(model.xyz,model.tangent,model.opacity);geometry=sha(model.xyz)+'.'+sha(model.tangent)+'.'+sha(model.opacity)}
 else throw Error('unknown geometry');
 function capture(q,exhaustive=false){
    const r=pixelRay(q,registry,reference),ready=tick();
    const data=reference?[lookup[q.view][q.y*r.camera.size[0]+q.x],null,null,null,null,null,null,null,null,null]:
                         native.pick(tree,r.frame,exhaustive);
    const [id,weight,runner,depth,centerZ,filtered,hits,used,tested,nodes]=data;
    const result={id,origin:r.origin,direction:r.direction,weight,runner,depth,centerZ,filtered,hits,used,tested,nodes};
    return {result,ready}
 }
 return {capture,geometry}
}
function open(scene,teacher,{mode='source'}={}){
 const start=tick();
 if(!Object.hasOwn(boot.catalog,scene)||!teachers.includes(teacher))throw Error('unknown scene or teacher');
 const key=scene+'-'+teacher,h=heads[key],pack=boot.packs[key];
 const ctx=context(scene);
 const {model,f,picks,n,net}=field(ctx,teacher);
 a.equal(h.model,teacher);a.equal(h.field,pack.sha);a.equal(h.source,pack.featureSha);a.equal(h.n,n);
 const cls=GSNClassifier18.bind(weights(h),weights(boot.latent.vocabulary),n);
 a.equal(cls.count,0);
 const prep=tick();net.finish();const staticMs=tick()-prep;
 a.equal(cls.count,0);
 const runtime=tick();
 const {geometry,capture}=picker(scene,teacher,mode,model,picks,n,h.source);
 const end=tick();
 const state=Object.freeze({scene,teacher,mode,geometry,n,feature:sha(f),source:h.source,head:h.sha,vocab:boot.latent.vocabulary.sha,
     assemblyMs:runtime-start,geometryMs:end-runtime,staticMs});
 function query(q){
   const start=tick(),{result:pick,ready}=capture(q),picked=tick();
   const sel=net.predict(pick.id),inst=tick();
   const pooled=lib.pooled11(f,sel.ids),pool=tick();
   let prediction=null,category=null,reason=null;
   if(pick.id<0)reason='miss';
   else if(pooled.seen===0||!pooled.mean.some(v=>v!==0))reason='empty_feature';
   else {
     prediction=cls.forward(pooled);
     const best=prediction.top[0];
     category={key:best.key,...boot.classes[best.key],similarity:best.cos}
   }
   const decoded=tick();
   const result={pick,ids:sel.ids,waves:sel.waves,events:sel.events,pooled,prediction,category,reason};
   const t=result.timings={ray:ready-start,pick:picked-ready,instance:inst-picked,anchor:sel.anchorMs,propagation:sel.propagateMs,
     pooling:pool-inst,mlp:prediction?.mlpMs||0,linear159:prediction?.linearMs||0,classification:decoded-pool};
   t.total=tick()-start;
   return result
 }
 return {state,query,pick:(q,{exhaustive=false}={})=>capture(q,exhaustive).result,
   check:()=>{a.equal(sha(f),state.feature);return cls.count}}
}
module.exports={open};
