'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),zlib=require('node:zlib');
const root=path.resolve(__dirname,'..'),tmp=process.env.P11_TMP, keys=require(tmp+'/keys.json');
const [scene,moduleName,...tags]=process.argv.slice(2);
const {makePure11}=require('./'+moduleName+'.js');
function bytes(a){return Buffer.from(a.buffer,a.byteOffset,a.byteLength)}
function hash(x){return crypto.createHash('sha256').update(x).digest('hex')}
function unit(f){
 for(let i=0;i<f.length;i+=32){
  let l=0;for(let k=0;k<32;k++)l+=f[i+k]**2;
  if(l>0){const r=1/Math.sqrt(l);for(let k=0;k<32;k++)f[i+k]*=r}
 }
 return f
}
function run(sc,teacher){
 const key=sc+'_'+teacher,{n,path:file,header,seeds,ply_sha,feature_sha,adj:adjSha}=keys[key];
 const adj=new Uint32Array(fs.readFileSync(tmp+'/'+sc+'.adj').buffer);
 if(hash(bytes(adj))!==adjSha)throw Error('adj');
 const blob=fs.readFileSync(root+'/ply/'+file);
 if(hash(blob)!==ply_sha)throw Error('PLY');
 const exact={f:new Float32Array(n*32),xyz:new Float32Array(n*3),dc:new Float32Array(n*3)};
 for(let i=0;i<n;i++){
  for(let k=0;k<3;k++){
   exact.xyz[i*3+k]=blob.readFloatLE(header+440*i+4*k);
   exact.dc[i*3+k]=blob.readFloatLE(header+440*i+24+4*k);
  }
  for(let k=0;k<32;k++)exact.f[i*32+k]=blob.readFloatLE(header+440*i+244+4*k)
 }
 if(hash(bytes(exact.f))!==feature_sha)throw Error('descriptor');
 unit(exact.f);let web;
 for(const tag of tags){
  const useWeb=tag.startsWith('W12');
  if(useWeb&&!web)web=require('./web12.cjs').load(sc,teacher,keys[key]);
  const {xyz,f,dc}=useWeb?web:exact,sha=hash(bytes(f));
  const start=performance.now();
  const net=makePure11({n,xyz,dc,adj,sc,teacher,...(useWeb?web.synapse:{})},f,tag);
  const buildMs=performance.now()-start,ids=[],rows=[],waves=[],events=[];
  for(const seed of seeds){
   const cpu=process.cpuUsage(),start=performance.now();
   const out=net.predict(seed);
   const ms=performance.now()-start,u=process.cpuUsage(cpu);
   if(out.ids.length&&(seed!==out.ids[0]||out.waves.at(-1)!==out.ids.length))throw Error('result');
   ids.push(Buffer.from(bytes(out.ids)));rows.push([seed,out.ids.length,ms,(u.user+u.system)/1000,out.waves.length,out.blocked]);waves.push(out.waves);
   events.push({...out.events,anchor:out.anchorMs,pulse:out.propagateMs,learned:out.learned});
  }
  if(hash(bytes(f))!==sha)throw Error('non-frozen field');
  const idBytes=Buffer.concat(ids);
  const proof={sc,teacher,tag,n,levels:useWeb?16:0,ply_sha,fieldPly:ply_sha,sha,adjSha,graph:net.d?.relay?hash(bytes(net.d.relay)):'',result:hash(idBytes),buildMs,stats:JSON.stringify(net.stats||{})};
  const dest=tmp+'/raw/'+key+'_'+tag;
  fs.writeFileSync(dest+'.bin',idBytes);fs.writeFileSync(dest+'.json',JSON.stringify({proof,rows,waves,events}));
  fs.writeFileSync(root+'/metrics/p11_ids/'+key+'_'+tag+'.json',JSON.stringify({proof,rows,waves,events}));
  console.log(key,tag,Math.round(buildMs),Math.round(idBytes.length/4/seeds.length))
 }
}
for(const t of (process.env.TEACHERS12||'sam1,sam2,dinov3,radio').split(','))run(scene,t)
