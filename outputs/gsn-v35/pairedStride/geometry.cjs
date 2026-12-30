'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Training-free intervention. Keep every coverage weight/cell/threshold fixed, swap exactly one adjacency array.
const path=require('node:path'),fs=require('node:fs'),A=require('node:assert/strict');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const root=(_spData+'/gsn-v35/'),s=process.argv[2],scene='d_'+s,tag=scene+'_sam2';
const code=path.resolve(__dirname,'../../gsn-v34/ray/worker29.js'),worker=require(code);
const seeds=JSON.parse(fs.readFileSync(0));
function read(folder){
 const m=JSON.parse(fs.readFileSync(root+folder+'/ready/'+scene+'.json'));
 function file(p,k){let v=fs.readFileSync(root+folder+'/'+p);A.equal(sha(v),m[k]);return v}
 return {m,file}
}
const c=read('coverage'),j=read('stride');
for(const key of ['scene','n','feature_sha','xyz_sha','geometry_sha','ply_sha'])A.equal(c.m[key],j.m[key]);
const n=c.m.n,b=c.file('ply/'+scene+'/sam2.ply','ply_sha'),f=new Float32Array(32*n),xyz=new Float32Array(3*n);
for(let i=0,o=c.m.header;i<n;i++,o+=440){
 new Uint8Array(xyz.buffer,i*12,12).set(b.subarray(o,o+12));new Uint8Array(f.buffer,i*128,128).set(b.subarray(o+244,o+372));
}
A.equal(sha(xyz),c.m.xyz_sha);A.equal(sha(f),c.m.feature_sha);
function arrays(a){
 return {n,xyz,adj:new Uint32Array(a.file('eval/'+scene+'.adj','adj_sha').buffer),
 codes:new Uint16Array(a.file('eval/learn/srisk8/'+tag+'.idx','idx').buffer),
 W:new Uint8Array(a.file('eval/learn/srisk8/'+tag+'.aff','W').buffer),
 weights:JSON.parse(a.file('models/time12/'+tag+'.json','time_sha')).w,
 read14:JSON.parse(a.file('models/end14/'+tag+'.json','end_sha')).sphere};
}
const base=arrays(c),remap=arrays(j);
function run(net){
 net.finish();
 let events=seeds.map(seed=>{
  const p=net.predict(seed),ids=Uint32Array.from(p.ids);
  A.equal(ids[0],seed);const size=Math.ceil(n/8),m=Buffer.alloc(size),t=Buffer.alloc(size);
  const q=net.d.row,edges=net.d.local;
  for(let k=0;k<ids.length;k++){
   const i=ids[k];m[i>>>3]|=128>>>(i%8);
   if(k>=ids.length-p.events.terminal)continue;
   for(let e=q[i];e<q[i+1];e++){
    const w=edges[e],j=w>>>12;
    if((w&4095)&&j!==seed)t[j>>>3]|=128>>>(j%8);
   }
  }
  let count=0;for(let a of t)while(a){a&=a-1;count++} A.equal(count,p.events.touched);
  return {seed,selected:ids.length,order:sha(ids),member_sha:sha(m),contact_sha:sha(t),mask:m.toString('base64'),touch:t.toString('base64'),ms:p.anchorMs+p.propagateMs,events:p.events,waves:p.waves};
 });
 return {stats:net.stats,graph:sha(net.d.local),events}
}
const run0=run(worker.makePure11(base,f,'learned-odds')),s0=run0.stats;
const hist=[s0.threshold,s0.low,s0.median,s0.pos,s0.neg];
const run1=run(worker.makePure11({...base,adj:remap.adj,histogram14:hist},f,'learned-odds'));
const run2=run(worker.makePure11(remap,f,'learned-odds'));
A.equal(run1.stats.threshold,s0.threshold);
const changed=Object.fromEntries(['ply_sha','geometry_sha','feature_sha','W','idx','time_sha','end_sha','adj_sha'].map(k=>[k,c.m[k]!==j.m[k]]));
process.stdout.write(JSON.stringify({scene,n,hash:sha(fs.readFileSync(code)),changed,cover:run0,edge:run1,stride:run2}));
