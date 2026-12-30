'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// A fresh V14 gate, graph and posterior. Only the implementation is shared with the shipped worker.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const sha=x=>crypto.createHash('sha256').update(x).digest('hex'),P=__dirname,O=path.resolve(P,'../..');
const R=(_spData+'/gsn-v35/minus'),W=O+'/gsn-v34/ray/worker29.js';
const input=JSON.parse(fs.readFileSync(0)),s=input.scene,seeds=input.seeds;assert.match(s,/^[a-z0-9_]+$/);
function checked(file,h){const data=fs.readFileSync(file);assert.equal(sha(data),h);return data}
const lock=JSON.parse(fs.readFileSync(P+'/locked.json'));checked(W,lock.worker);
const meta=JSON.parse(checked(P+'/weights/'+s+'.json',lock.models[s]));assert.equal(s,meta.scene);
const worker=require(W);const n=meta.n,pre=O+'/gsn-v14/ply/'+s+'/sam2';
const m=JSON.parse(fs.readFileSync(pre+'.json'));assert.equal(n,m.n);
const data=fs.readFileSync(pre+'.ply').subarray(m.header);assert.equal(data.length,440*n);
const field=new Float32Array(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength));
const xyz=new Float32Array(n*3),f=new Float32Array(n*32);
for(let i=0;i<n;i++){xyz.set(field.subarray(i*110,i*110+3),3*i);f.set(field.subarray(110*i+61,110*i+93),32*i)}
assert.equal(sha(xyz),meta.xyz_sha);assert.equal(sha(f),meta.feature_sha);
function array(t,p,k,c){let b=checked(R+p,meta[k]);assert.equal(b.length,t.BYTES_PER_ELEMENT*c);return new t(b.buffer,b.byteOffset,c)}
const adj=array(Uint32Array,'/adj/'+s+'.adj','adj_sha',n*12);
const codes=array(Uint16Array,'/synapse/'+s+'.idx','codes',n);
const A=array(Uint8Array,'/synapse/'+s+'.aff','W',2048*2048);
const weights=JSON.parse(checked(P+'/time12/'+s+'_sam2.json',meta.time)).w;
const read14=JSON.parse(checked(P+'/end14/'+s+'_sam2.json',meta.end)).sphere;
const t0=performance.now(),net=worker.makePure11({n,xyz,adj,codes,W:A,weights,read14},f,'learned-odds');
net.finish();const build_ms=performance.now()-t0;
const events=seeds.map(seed=>{
 assert.ok(Number.isInteger(seed)&&seed>=0&&seed<n);
 const d=net.predict(seed),ids=Uint32Array.from(d.ids);assert.equal(ids[0],seed);
 assert.equal(d.seedThreshold,meta.T);
 const packed=Buffer.alloc(Math.ceil(n/8));
 for(const j of ids){assert.ok(j<n);packed[j>>>3]|=128>>>(j%8)}
 return {seed,valid:codes[seed]!==0,count:ids.length,events:d.events,waves:d.waves,threshold:d.seedThreshold,anchor:d.anchorMs,propagation:d.propagateMs,ms:d.anchorMs+d.propagateMs,order:sha(ids),member_sha:sha(packed),packed:packed.toString('base64')}
});
process.stdout.write(JSON.stringify({scene:s,n,graph:sha(net.d.local),build_ms,events}));
