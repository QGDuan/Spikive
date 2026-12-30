'use strict';
// Node API: one loaded 3-D field, repeated independent ray hits by their zero-based Gaussian ID.
const fs=require('node:fs'),zlib=require('node:zlib'),crypto=require('node:crypto'),assert=require('node:assert/strict'),path=require('node:path');
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
function openField(field,ply) {
 const pkg=fs.readFileSync(field),sz=pkg.readUInt32LE(),cfg=JSON.parse(pkg.subarray(4,sz+4));
 const {n,weights,read14,scene,teacher}=cfg;
 assert.equal(require('./fields/index.json')[scene+'_'+teacher],hash(pkg));
 assert(n>0 && n<1048576 && cfg.stride===110);
 const r=zlib.inflateSync(pkg.subarray(sz+4));let pos=0;
 function take(T,count,k){
  const end=pos+count*T.BYTES_PER_ELEMENT;
  const v=new T(r.buffer.slice(r.byteOffset+pos,r.byteOffset+end));pos=end;
  assert.equal(hash(v),cfg[k]);return v
 }
 const adj=take(Uint32Array,12*n,'adj'),codes=take(Uint16Array,n,'codes'),W=take(Uint8Array,2048*2048,'W');
 assert.equal(pos,r.length);
 const xyz=new Float32Array(3*n),f=new Float32Array(32*n);
 const fd=fs.openSync(ply,'r');const block=8192;
 try{
  for(let i=0;i<n;i+=block){
   const m=Math.min(block,n-i);
   const a=new Float32Array(m*110);
   assert.equal(fs.readSync(fd,a,0,a.byteLength,cfg.header+i*440),a.byteLength);
   for(let k=0;k<m;k++){
    xyz.set(a.subarray(110*k,110*k+3),3*(i+k));
    f.set(a.subarray(110*k+61,110*k+93),32*(i+k));
   }
  }
 }finally{fs.closeSync(fd)}
 assert.equal(hash(xyz),cfg.xyz);assert.equal(hash(f),cfg.feature);
 for(let i=0;i<f.length;i+=32){
  let v=0;for(let j=i;j<i+32;j++)v+=f[j]**2;
  if(v>0){v=1/Math.sqrt(v);for(let j=i;j<i+32;j++)f[j]*=v}
 }
 const net=require('./core.cjs').makePure11({n,xyz,adj,codes,W,weights,read14},f,'learned-odds');
 return {scene,teacher,n,click(seed){
  if(!Number.isInteger(seed)||seed<0||seed>=n)throw RangeError('Gaussian ID out of range');
  const a=net.predict(seed);
  return {seed,ids:a.ids,events:a.events,waves:a.waves,ms:a.anchorMs+a.propagateMs}
 }}
}
module.exports={openField};
if(require.main===module){
 const [file,ply,id,out]=process.argv.slice(2);
 if(!out)throw Error('Usage: node spikive.cjs field.gsn source.ply seed output.i32');
 const t=performance.now(),field=openField(file,ply),prep=performance.now()-t;
 const {ids,...a}=field.click(Number(id));
 fs.writeFileSync(out,ids,{flag:'wx'});
 console.log(JSON.stringify({scene:field.scene,teacher:field.teacher,prep_ms:prep,n:ids.length,ids_sha:hash(ids),...a}));
}
