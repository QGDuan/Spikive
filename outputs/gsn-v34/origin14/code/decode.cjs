'use strict';
// No archived synapse pack, compiled graph, addresses, weight array, thresholds or 3D answers are used for inference.
const fs=require('node:fs'),P=require('node:path'),z=require('node:zlib'),A=require('node:assert/strict');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const R=P.resolve(__dirname,'..'),H=P.dirname(R),W=P.dirname(H)+'/gsn-v14',old=W+'/ray',dir=process.argv[2]||R+'/models',out=process.argv[3]||R+'/proof';
const read=p=>fs.readFileSync(p,'utf8'),json=p=>JSON.parse(read(p)),lib=require(old+'/decode12.js');
const b=JSON.parse(read(old+'/boot12.js').trim().split('=').slice(1).join('=').replace(/;$/,'')),packs=json(dir+'/learned.json');
fs.mkdirSync(out,{recursive:true});
const M=W+'/fresh/metrics',rows=fs.readFileSync(M+'/fresh14_rays.csv');
const plan=rows.toString().trim().split(/\r?\n/).slice(1).map(v=>{let [scene,idx,view,draw,x,y]=v.split(',');return{scene,view:+view,x:+x,y:+y}});
A.equal(plan.length,600);A.equal(Object.keys(packs).length,8);
function get(key){
 const train=key.endsWith('-syn'),m=(train?packs:b.packs)[key],path=train?dir:old;
 const bytes=Buffer.concat(m.parts.map(f=>fs.readFileSync(path+'/data10/'+f)));
 A.equal(sha(bytes),m.sha);const raw=new Uint8Array(z.inflateSync(bytes));A.equal(raw.length,m.raw);
 return lib.decodeArrays(m,raw);
}
function run(s){
 const k=s+'-sam2',g=get(s+'-gs'),shared=lib.prepare(get(s+'-geo'),g.order,b.catalog[s]),patch=get(k+'-pose');
 const xyz=lib.poseModel(g,patch).xyz,picks=lib.posePicks(shared,patch),meta=packs[k+'-syn'],n=meta.n;
 const l=lib.unpackSynapse12(get(k+'-syn'),n,g.order,meta),f=lib.vector12(get(k),n,g.order).f;
 A.equal(meta.method,'srisk8');A.equal(meta.style,'odds');A.equal(meta.levels,255);
 A.equal(sha(l.W),meta.sourceW);A.equal(sha(l.codes),meta.sourceIx);
 const net=lib.makePure11({n,xyz,adj:shared.adj,topology:shared.topology,...l},f,'learned-'+meta.style);
 net.finish();
 const hashes={xyz:sha(xyz),adj:sha(shared.adj),feature:sha(f),codes:sha(l.codes),W:sha(l.W),t:sha(Float64Array.from(l.weights)),end:sha(Float64Array.from(l.read14)),graph:sha(net.d.local),row:sha(net.d.row)};
 const items=[],chunks=[];
 for(const {view,x,y}of plan.filter(o=>o.scene===s)){
   const cam=b.catalog[s].find(c=>c.view===view); const start=performance.now();
   const seed=picks[view][cam.size[0]*y+x],then=performance.now();
   const r=net.predict(seed),finish=performance.now(),buf=Buffer.from(Uint32Array.from(r.ids).buffer);
   chunks.push(buf);items.push({seed,view,x,y,ms:finish-then,elapsed:finish-start,n:r.ids.length,waves:r.waves.length,events:r.events,sha:sha(buf)});
 }
 const all=Buffer.concat(chunks);fs.writeFileSync(out+'/'+s+'.ids',all);
 fs.writeFileSync(out+'/'+s+'.json',JSON.stringify({scene:s,teacher:'sam2',synapse:meta.sha,n,items,hashes,sha:sha(all)}));
 console.log(s,items.length,all.length,sha(all));
}
for(const k of Object.keys(packs))run(k.split('-sam2-syn')[0]);
// Release answers become available to this program only after all of the predictions are made.
const archive=json(M+'/fresh14_web_V14.json');A.equal(sha(rows),archive.lock.rays);
for(const [k,h]of Object.entries(archive.assets))A.equal(sha(fs.readFileSync(old+'/'+k)),h);
for(const prev of archive.replays.filter(r=>r.teacher==='sam2')){
 const path=out+'/'+prev.scene+'.json',result=json(path);
 A.equal(result.n,prev.n);A.equal(result.items.length,prev.items.length);
 result.same=result.sha===prev.result;
 for(let i=0;i<result.items.length;i++){
  const r=result.items[i],q=prev.items[i];
  A.deepEqual([r.view,r.x,r.y],[q.view,q.x,q.y]);
  r.pickMatch=r.seed===q.seed;r.orderMatch=r.sha===q.sha;r.countMatch=r.n===q.n;r.wavesMatch=r.waves===q.waves;
  r.eventMatch=Object.keys(q.events).every(k=>q.events[k]===r.events[k]);
 }
 fs.writeFileSync(path,JSON.stringify(result));console.log(prev.scene,result.same,...['pickMatch','orderMatch','countMatch','wavesMatch','eventMatch'].map(k=>result.items.filter(v=>v[k]).length));
}
fs.writeFileSync(out+'/proof.json',JSON.stringify({release:'SAM2-W14-retrained',archive:sha(fs.readFileSync(M+'/fresh14_web_V14.json')),registered:archive.lock,runtime:process.version,teacher:'sam2'}));
