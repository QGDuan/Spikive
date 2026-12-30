// Assert packed appearance and camera ownership byte for byte, including hidden surfaces.
'use strict';
const path=require('node:path'),fs=require('node:fs'),crypto=require('node:crypto'),zlib=require('node:zlib'),A=require('node:assert/strict');
const here=path.resolve(__dirname,'../../gsn-v13/ray'),destination=process.env.R+'/wave';
const {decodeArrays,decodeModel,poseModel}=require(here+'/decode12.js');
const manifest=require(here+'/data10/manifest.json'),catalog=require(here+'/cameras9.json');
const source=fs.readFileSync(destination+'/decode12.js','utf8');
const {corrected14,camera14}=new Function('module',source+'\nreturn {corrected14,camera14};')({exports:{}});
const old=fs.readFileSync(here+'/play12.js','utf8'),start=old.indexOf(' const {R,T}=camera(),{xyz,tangent}=model'),end=old.indexOf(' if(keep&&frame)',start);A(start>=0&&end>start);
const oldCamera=new Function('model','camera','let vertices,axes,buckets,nextDepth,sceneSerial=0;'+old.slice(start,end)+'return {vertices,axes}');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const pack=k=>{const m=manifest[k],b=Buffer.concat(m.parts.map(n=>fs.readFileSync(here+'/data10/'+n)));A.equal(sha(b),m.sha);return decodeArrays(m,new Uint8Array(zlib.inflateSync(b)))};
const same=(actual,expected)=>{
 let count=0;
 for(const k of Object.keys(expected)){
  const v=expected[k];A.equal(v.constructor,actual[k].constructor,k);
  if(ArrayBuffer.isView(v)){
   A(Buffer.from(v.buffer,v.byteOffset,v.byteLength).equals(Buffer.from(actual[k].buffer,actual[k].byteOffset,actual[k].byteLength)),k);
   count+=v.byteLength
  }else if(typeof v==='number')A.equal(actual[k],v);
  else count+=same(actual[k],v)
 }
 return count
};
const history=[];
for(const sc in catalog){
 const g=pack(sc+'-gs'),pristine=decodeModel(g);
 for(const t of ['sam1','sam2','dinov3','radio']){
  const p=pack(sc+'-'+t+'-pose'),full=poseModel(g,p),fast=corrected14(g,pristine,p);
  const appearance=same(fast,full);
  let bytes=0;
  for(const camera of catalog[sc])bytes+=same(camera14(fast,camera),oldCamera(full,()=>camera));
  history.push({scene:sc,teacher:t,n:g.order.length,appearance,projections:catalog[sc].length,bytes});
  console.log(sc,t,g.order.length,appearance,bytes)
 }
}
A.equal(history.length,32);fs.writeFileSync('metrics/verified.json',JSON.stringify(history,null,1));
console.log('PASS',history.length,history.reduce((s,x)=>s+x.projections,0),'projections');
