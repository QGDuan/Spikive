'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
const fs=require('node:fs'),P=require('node:path'),z=require('node:zlib'),A=require('node:assert/strict');
const O=P.resolve(__dirname,'../..'),D=(_spData+'/spikive-0/training'),R=O+'/gsn-v33s-release/ray';
const lib=require(R+'/worker29.js');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const boot=JSON.parse(fs.readFileSync(R+'/boot12.js','utf8').trim().split('=').slice(1).join('=').replace(/;$/,''));
function load(k){
 A.ok(/^[a-z0-9]+-(gs|geo|sam2|sam2-pose)$/.test(k));
 const m=boot.packs[k],u=Buffer.concat(m.parts.map(f=>fs.readFileSync(R+'/data10/'+f)));A.equal(sha(u),m.sha)
 return lib.decodeArrays(m,new Uint8Array(z.inflateSync(u)));
}
function run(s){
 const raw=load(s+'-gs'),meta=boot.packs[s+'-sam2'],n=meta.n,adj=lib.prepare(load(s+'-geo'),raw.order,boot.catalog[s]).adj;
 const xyz=lib.poseModel(raw,load(s+'-sam2-pose')).xyz,vec=lib.vector12(load(s+'-sam2'),n,raw.order),f=vec.f;
 A.equal(f.length,n*32);A.equal(xyz.length,n*3);A.equal(adj.length,n*12)
 const root=D+'/'+s;fs.mkdirSync(root,{recursive:true})
 for(const [key,value] of Object.entries({'xyz.f32':xyz,'adj.u32':adj,'f.f32':f})){
   let p=root+'/'+key;if(fs.existsSync(p)){A.equal(sha(fs.readFileSync(p)),sha(value));continue;}
   fs.writeFileSync(p+'.tmp',value);fs.renameSync(p+'.tmp',p)
 }
 const obj={scene:s,n,xyz:sha(xyz),adj:sha(adj),feature:sha(f),meta_feature:meta.featureSha,mode:vec.path,web_pack:meta.sha};
 fs.writeFileSync(root+'/expand.json',JSON.stringify(obj,null,2));console.log(s,n,vec.path,obj.feature)
}
for(const s of Object.keys(boot.catalog))run(s)
