'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Isolated second implementation for agreement testing. Only direct physical row identifiers enter.
const path=require('node:path'),fs=require('node:fs'),A=require('node:assert/strict');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const worker=require(path.resolve(__dirname,'../../gsn-v34/ray/worker29.js'));
const root=(_spData+'/gsn-v35/coverage/'),scene=process.argv[2],tag=scene+'_sam2';
A.match(scene,/^d_[a-zA-Z0-9_]+$/);
const seeds=JSON.parse(fs.readFileSync(0)),meta=JSON.parse(fs.readFileSync(root+'ready/'+scene+'.json'));
A.equal(meta.scene,scene);A.equal(meta.teacher,'sam2');const n=meta.n;
function file(s,k){const b=fs.readFileSync(root+s);A.equal(sha(b),meta[k]);return b}
const p=file('ply/'+scene+'/sam2.ply','ply_sha');
const a=p.subarray(meta.header);A.equal(a.length,n*440);
const arr=new Float32Array(a.buffer.slice(a.byteOffset,a.byteOffset+a.byteLength));
const xyz=new Float32Array(3*n),f=new Float32Array(32*n);
for(let i=0;i<n;i++){xyz.set(arr.subarray(i*110,i*110+3),i*3);f.set(arr.subarray(i*110+61,i*110+93),i*32)}
A.equal(sha(f),meta.feature_sha);A.equal(sha(xyz),meta.xyz_sha);
const adj=new Uint32Array(file('eval/'+scene+'.adj','adj_sha').buffer);
const codes=new Uint16Array(file('eval/learn/srisk8/'+tag+'.idx','idx').buffer);
const W=new Uint8Array(file('eval/learn/srisk8/'+tag+'.aff','W').buffer);
const weights=JSON.parse(file('models/time12/'+tag+'.json','time_sha')).w;
const read14=JSON.parse(file('models/end14/'+tag+'.json','end_sha')).sphere;
A.equal(adj.length,12*n);A.equal(codes.length,n);A.equal(W.length,2048*2048);
const net=worker.makePure11({n,xyz,adj,codes,W,weights,read14},f,'learned-odds');net.finish();
const results=seeds.map(seed=>{A.ok(Number.isInteger(seed)&&seed>=0&&seed<n);
 const d=net.predict(seed),ids=Uint32Array.from(d.ids);A.equal(ids[0],seed);
 return {seed,ids:Array.from(ids),sha:sha(ids),ms:d.anchorMs+d.propagateMs}});
process.stdout.write(JSON.stringify({scene,n,results,graph:sha(net.d.local)}))
