// Input: already-frozen 32-channel fields. All conditions share the original geometric PLY and single decoder.
'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),tmp=process.env.P11_TMP;
const keys=require(tmp+'/keys.json'),{makePure11}=require('./p11bidirect.js');
function bytes(x){return Buffer.from(x.buffer,x.byteOffset,x.byteLength)}
function hash(x){return crypto.createHash('sha256').update(x).digest('hex')}
function load(file,typ){const z=fs.readFileSync(file);return new typ(z.buffer,z.byteOffset,z.length/typ.BYTES_PER_ELEMENT)}
const [sc,...tags]=process.argv.slice(2),key=sc+'_dinov3';
const {n,header,path:file,seeds,ply_sha,adj:adjSha,feature_sha}=keys[key];
const blob=fs.readFileSync(path.resolve(__dirname,'../../gsn-v10/ply',file));
const adj=load(tmp+'/'+sc+'.adj',Uint32Array);
if(hash(blob)!==ply_sha||hash(bytes(adj))!==adjSha)throw Error('base');
const xyz=new Float32Array(3*n),base=new Float32Array(32*n);
for(let i=0;i<n;i++){
 for(let j=0;j<3;j++)xyz[3*i+j]=blob.readFloatLE(header+i*440+4*j);
 for(let k=0;k<32;k++)base[32*i+k]=blob.readFloatLE(header+i*440+244+4*k);
}
if(hash(bytes(base))!==feature_sha)throw Error('reference');
for(const tag of tags){
 const f=tag==='V10'?base:load(tmp+'/features/'+sc+'_'+tag+'.bin',Float32Array);
 const sha=hash(bytes(f));
 for(let i=0;i<f.length;i+=32){
  let l=0;for(let k=0;k<32;k++)l+=f[i+k]**2;
  if(l>0){const r=1/Math.sqrt(l);for(let k=0;k<32;k++)f[i+k]*=r}
 }
 const frozen=hash(bytes(f));
 const net=makePure11({n,xyz,adj},f),ids=[],rows=[],waves=[];
 for(const seed of seeds){
  const t=performance.now(),clock=process.cpuUsage(),out=net.predict(seed),cpu=process.cpuUsage(clock);
  ids.push(bytes(out.ids));waves.push(out.waves);
  rows.push([seed,out.ids.length,performance.now()-t,(cpu.user+cpu.system)/1000,out.waves.length,out.blocked]);
 }
 if(hash(bytes(f))!==frozen)throw Error('feature drift');
 const out=Buffer.concat(ids),dest=tmp+'/raw/'+key+'_'+tag;
 const proof={sc,teacher:'dinov3',tag,n,ply_sha,sha,adjSha,frozen,result:hash(out),...net.stats};
 fs.writeFileSync(dest+'.bin',out);
 fs.writeFileSync(dest+'.json',JSON.stringify({proof,rows,waves}));
 console.log(sc,tag,net.stats.threshold,net.stats.low,ids.length);
}
