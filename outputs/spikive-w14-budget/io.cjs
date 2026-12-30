'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),A=require('node:assert/strict');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const read=fs.readFileSync,json=p=>JSON.parse(read(p));
const w=path.resolve(__dirname,'../gsn-v02-budget-release/ray');
const data=path.join(process.env.SPIKIVE_DATA||path.resolve(__dirname,'../../data'),'spikive-0/training');
const lib=require(w+'/worker29.js');
global.window=global;require(w+'/boot12.js');require(w+'/boot33.js');require(w+'/views31.js');
function raw(desc,folder){
 const b=Buffer.concat(desc.parts.map(name=>read(w+'/'+folder+name)));
 A.equal(sha(b),desc.sha);A.equal(desc.kind,'deflate');
 return zlib.inflateSync(b)
}
global.W10read=async (desc,folder)=>raw(desc,folder);
function unpack(desc,folder='data10/'){return lib.decodeArrays(desc,raw(desc,folder))}
function optics(s){
 const extra=GSN29.surfaces[s];
 if(extra)return unpack(extra,extra.dir);
 return lib.poseModel(unpack(BOOT.packs[s+'-gs']),unpack(BOOT.packs[s+'-sam2-pose']))
}
function readArray(file,T,h){
 const b=read(file);A.equal(sha(b),h);
 return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)
}
function tensors(s){
 const dir=data+'/'+s+'/',base=json(dir+'base.json'),{n}=base;
 const xyz=readArray(dir+'xyz.f32',Float32Array,base.xyz),adj=readArray(dir+'adj.u32',Uint32Array,base.adj);
 const f=readArray(dir+'f.f32',Float32Array,base.f);
 return {base,xyz,adj,f,n}
}
module.exports={w,lib,A,read,fs,path,json,sha,optics,tensors};
