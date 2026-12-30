// Precompute ONLY the deterministic histogram parameters of the released RVQ field.
// No graph responses, probes, class labels or activation masks are read.
'use strict';
const fs=require('node:fs'),crypto=require('node:crypto'),zlib=require('node:zlib'),A=require('node:assert/strict'),path=require('node:path');
const here=path.resolve(__dirname,'../../gsn-v13/ray');
const {decodeArrays,prepare,vector12}=require(here+'/decode12.js');
const manifest=require(here+'/data10/manifest.json');
const source=fs.readFileSync(here+'/decode12.js','utf8');
const begin=source.indexOf(' const N=256,near='),end=source.indexOf(' const syn=(a,b)',begin);A(begin>0&&end>begin);
const run=new Function('n','f','adj',source.slice(begin,end)+'return [threshold,low,median,pos,neg];');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const pack=k=>{const m=manifest[k],b=Buffer.concat(m.parts.map(n=>fs.readFileSync(here+'/data10/'+n)));A.equal(sha(b),m.sha);return decodeArrays(m,new Uint8Array(zlib.inflateSync(b)))};
const result={};
for(const k of Object.keys(manifest).filter(key=>key.endsWith('-gs'))){
 const sc=k.slice(0,-3),g=sc+'-geo',order=pack(k).order;
 const {n,adj}=prepare(pack(g),order,[]);
 for(const t of ['sam1','sam2','dinov3','radio']){
  const tag=sc+'-'+t,meta=manifest[tag];A.equal(meta.n,n);A.equal(meta.teacher,t);
  const {f}=vector12(pack(tag),n,order);const values=run(n,f,adj);
  A(values.every(Number.isFinite));
  result[tag]={appearance:manifest[k].sha,adjacency:manifest[g].sha,field:meta.sha,values};
 }
}
A.equal(Object.keys(result).length,32);
fs.writeFileSync(process.argv[2]||path.join(__dirname,'histograms.json'),JSON.stringify(result,null,1)+'\n');
