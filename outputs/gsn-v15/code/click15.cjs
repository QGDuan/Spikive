// Only full-precision inputs and this field's learned weights, no other model is consulted.
'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const decoder=require(path.resolve(__dirname,'../../gsn-v14/ray/decode12.js'));
const [dir,seedArg]=process.argv.slice(2);
function read(name,T){
 const b=fs.readFileSync(path.join(dir,name));return new T(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength))
}
function hash(a){return crypto.createHash('sha256').update(a).digest('hex')}
const seed=Number(seedArg),link=JSON.parse(fs.readFileSync(dir+'/info.json'));
const f=read('feature',Float32Array),xyz=read('xyz',Float32Array),adj=read('adj',Uint32Array),n=xyz.length/3;
const codes=read('codes',Uint16Array),W=read('W',Uint8Array);
assert.equal(hash(adj),link.adj_sha);assert.equal(hash(f),link.feature_sha);
for(let i=0;i<f.length;i+=32){
 let length=0;for(let k=0;k<32;k++)length+=f[i+k]**2;
 if(length>0){const factor=1/Math.sqrt(length);for(let k=0;k<32;k++)f[i+k]*=factor}
}
const net=decoder.makePure11({n,xyz,adj,codes,W,weights:link.weights,read14:link.read14},f,'learned-odds');
const before=process.cpuUsage(),start=performance.now(),p=net.predict(seed);
const elapsed=performance.now()-start,cpu=process.cpuUsage(before);
assert.equal(p.ids[0],seed);
fs.writeFileSync(dir+'/ids',p.ids);
console.log(JSON.stringify({seed,points:p.ids.length,checksum:hash(p.ids),ends:p.waves,events:p.events,anchor_ms:p.anchorMs,propagate_ms:p.propagateMs,predict_ms:elapsed,cpu_ms:(cpu.user+cpu.system)/1000}));
