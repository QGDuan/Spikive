// Reuse the packaged decoder, with all photographs and scene labels excluded.
const path=require('node:path'),fs=require('node:fs'),z=require('node:zlib'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const root=path.join(__dirname,'..','ray'),scratch=process.argv[2];
const {pooled11,decodeArrays,features}=require(path.join(root,'decode11.js'));
const {Latent11}=require(path.join(root,'latent11.js'));
const boot=JSON.parse(fs.readFileSync(path.join(root,'boot11.js'),'utf8').slice(12,-1));
function arrayBuffer(b){return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)}
function sha(buf){return crypto.createHash('sha256').update(buf).digest('hex')}
function read(meta,base){
 const b=Buffer.concat(meta.parts.map(k=>fs.readFileSync(path.join(base,k))));
 assert.equal(sha(b),meta.sha);
 const a=z.inflateSync(b);assert.equal(a.length,meta.raw);
 return a
}
function get(k){
 const m=boot.packs[k];return decodeArrays(m,new Uint8Array(read(m,path.join(root,'data10'))))
}
const bank=arrayBuffer(read(boot.latent.vocabulary,root));
let emitted=0;
for(const group of JSON.parse(fs.readFileSync(path.join(scratch,'groups.json'),'utf8'))){
 const scene=group.scene,key=scene+'-'+group.t,meta=boot.packs[key];
 const {order}=get(scene+'-gs'),field=get(key),f=features(field,order.length,order);
 assert.equal(sha(field.readout),meta.mlpSha);
 const decoder=Latent11.unpack(arrayBuffer(field.readout),bank,meta.n);
 const empty=Latent11.match(decoder,pooled11(f,new Uint32Array()));
 assert.equal(empty.seen,0);assert.deepEqual(empty.top,[]);
 const pts=new Uint32Array(arrayBuffer(fs.readFileSync(path.join(scratch,key+'.ids'))));
 const offsets=group.offsets,n=offsets.length-1;
 const vec=new Float32Array(1152*n),mu=new Float32Array(32*n),logs=[];
 for(let j=0;j<n;j++){
  const ids=pts.subarray(offsets[j],offsets[j+1]);
  const p=pooled11(f,ids),h=Latent11.match(decoder,p);
  if(h.seen){vec.set(h.feature,1152*j);mu.set(p.mean,32*j)}
  logs.push({seen:h.seen,ms:h.ms,pool:p.ms,top:h.top.map(c=>c.key),cos:h.top.map(c=>c.cos)});
  emitted++
 }
 fs.writeFileSync(path.join(scratch,key+'.json'),JSON.stringify(logs));
 fs.writeFileSync(path.join(scratch,key+'.vec'),Buffer.from(vec.buffer));
 fs.writeFileSync(path.join(scratch,key+'.mu'),Buffer.from(mu.buffer));
}
console.log('semantic clicks',emitted);
