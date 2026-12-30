const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Explicit supervised archive. This executable is never called by the feature exporter or the unsupervised branch.
'use strict';
const fs=require('node:fs'),P=require('node:path'),z=require('node:zlib'),A=require('node:assert/strict');
const O=P.resolve(__dirname,'../..'),D=(_spData+'/spikive-0'),R=O+'/gsn-v33s-release/ray';
const lib=require(R+'/worker29.js'),sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const get=f=>JSON.parse(fs.readFileSync(f,'utf8')),boot=n=>JSON.parse(fs.readFileSync(R+'/boot'+n+'.js','utf8').split('\n')[0].split('=').slice(1).join('=').replace(/;$/,''));
const a=boot(12),b=boot(33),ref8=get(O+'/gsn-v34/origin14/exact/ray/learned.json'),ref20=get(O+'/gsn-v35/studio/proof/release35.json').hashes;
function load(m,where='data10'){
 const u=Buffer.concat(m.parts.map((f,i)=>{let chunk=fs.readFileSync(R+'/'+where+'/'+f);if(m.pieces)A.equal(sha(chunk),m.pieces[i]);return chunk}));A.equal(sha(u),m.sha);
 return lib.decodeArrays(m,new Uint8Array(z.inflateSync(u)));
}
function put(path,v){if(fs.existsSync(path)){A.equal(sha(fs.readFileSync(path)),sha(v));return}fs.writeFileSync(path+'.part',v);fs.renameSync(path+'.part',path)}
function run(s){
 let clean=get(D+'/training/'+s+'/base.json'),x,meta,g,wHash,cHash;
 if(s.startsWith('d_')){
  meta=b.w14[s];g=ref20[s];A.equal(g.sha,meta.sha);A.equal(g.graph,meta.graphSha);
  const {xyz,adj,W,codes,f,temporal,end14}=load(meta,'w14d');
  A.equal(sha(xyz),clean.xyz);A.equal(sha(adj),clean.adj);A.equal(sha(f),clean.f);
  A.equal(g.features,clean.f);A.equal(g.adj,clean.adj);A.equal(g.xyz,clean.xyz);
  x={W,codes,weights:Array.from(temporal),read14:Array.from(end14)};wHash=g.W;cHash=g.idx
 }else{
  const k=s+'-sam2-syn';meta=a.packs[k];g=ref8[k];A.equal(g.sha,meta.sha);
  const {order}=load(a.packs[s+'-gs']);
  x=lib.unpackSynapse12(load(meta),meta.n,order,meta);
  A.equal(g.sourceW,meta.sourceW);A.equal(g.sourceIx,meta.sourceIx);wHash=g.sourceW;cHash=g.sourceIx
 }
 A.equal(meta.n,clean.n);A.equal(x.W.length,2048*2048);A.equal(x.codes.length,meta.n);
 A.deepEqual(x.weights,clean.weights);A.deepEqual(x.read14,clean.read14);
 A.equal(sha(x.W),wHash);A.equal(sha(x.codes),cHash);
 const root=D+'/with-mask/'+s;fs.mkdirSync(root,{recursive:true});
 const record={n:meta.n,W:wHash,codes:cHash,scene:s,teacher:'sam2',supervised:true,packet:meta.sha};
 put(root+'/W.u8',x.W);put(root+'/codes.u16',x.codes);
 for(let [key,h] of [['W.u8',wHash],['codes.u16',cHash]])A.equal(sha(fs.readFileSync(root+'/'+key)),h);
 put(root+'/meta.json',Buffer.from(JSON.stringify(record,null,2)));
 console.log('OK',s,meta.n,wHash,cHash)
}
const keys=Object.keys(a.catalog).concat(Object.keys(b.w14));A.equal(keys.length,28);
for(const s of keys)run(s);
