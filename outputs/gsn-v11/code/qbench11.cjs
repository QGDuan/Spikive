// Node playback uses the browser's mask-free decoder, with either PLY columns or frozen web descriptors.
'use strict';
const path=require('node:path'),crypto=require('node:crypto'),zlib=require('node:zlib'),fs=require('node:fs');
const {makePure11}=require(process.env.P11_DECODER||'./q11.js');
const root=path.resolve(__dirname,'../../gsn-v10'),tmp=process.env.P11_TMP||'/dev/shm/gsn11/pulse',source=(process.env.P11_SITE==='1'?path.resolve(__dirname,'..'):root)+'/ray/data10/';
const modem=process.env.P11_SITE==='1'?require('../ray/decode11.js'):require(root+'/ray/decode9.js'),{decodeArrays,poseModel}=modem,manifest=require(source+'manifest.json'),keys=require(tmp+'/keys.json');
function bytes(a){return Buffer.from(a.buffer,a.byteOffset,a.byteLength)}
function hash(x){return crypto.createHash('sha256').update(x).digest('hex')}
function load(file,T){
 const b=fs.readFileSync(file);
 return new T(b.buffer,b.byteOffset,b.byteLength/T.BYTES_PER_ELEMENT)
}
function get(tag,only=[]){
 const meta=manifest[tag];
 const packed=Buffer.concat(meta.parts.map(name=>fs.readFileSync(source+name)));
 if(hash(packed)!==meta.sha)throw Error(tag);
 const map=only.length?Object.fromEntries(only.map(k=>[k,meta.map[k]])):meta.map;
 return decodeArrays({...meta,map},zlib.inflateSync(packed))
}
function unit(f){
 for(let i=0;i<f.length;i+=32){
  let l=0;for(let k=0;k<32;k++)l+=f[i+k]**2;
  if(l>0){const r=1/Math.sqrt(l);for(let k=0;k<32;k++)f[i+k]*=r}
 }
 return f
}
function compressed(sc,t,n){
 const g=get(sc+'-gs'),patch=get(sc+'-'+t+'-pose'),{xyz}=poseModel(g,patch);
 const d=get(sc+'-'+t,['codes','books']),levels=d.codes.length/n;
 if(process.env.P11_SITE==='1'){
  const cams=require('../ray/cameras9.json')[sc],data=modem.prepare(get(sc+'-geo'),g.order,cams),picks=modem.posePicks(data,patch);
  const entry=keys[sc+'_'+t];
  if(hash(bytes(data.adj))!==entry.adj||levels!==17)throw Error('V11 actual package');
  entry.coords.forEach(([v,x,y],i)=>{
   const w=cams.find(a=>a.view===v).size[0];if(picks[v][x+y*w]!==entry.seeds[i])throw Error('V11 seed mismatch')
  });
  return {xyz,f:modem.features(d,n,g.order)}
 }
 const book=Float32Array.from(d.books,h=>{const exp=(h>>10)&31;return ((h&32768)?-1:1)*(exp?(1024+(h&1023))*2**(exp-25):(h&1023)*2**(-24))});
 const f=new Float32Array(n*32);
 for(let i=0;i<n;i++)for(let l=0;l<levels;l++) {
  const p=32*(l*256+d.codes[l*n+i]),idx=32*g.order[i];for(let k=0;k<32;k++)f[idx+k]+=book[p+k]
 }
 return {xyz,f:unit(f)}
}
function run(sc,teacher,tags){
 const key=sc+'_'+teacher,{n,path:file,header,seeds,ply_sha,feature_sha,adj:adjSha}=keys[key];
 const adj=load(tmp+'/'+sc+'.adj',Uint32Array);
 if(hash(bytes(adj))!==adjSha)throw Error('adj');
 const blob=fs.readFileSync(root+'/ply/'+file);
 if(hash(blob)!==ply_sha)throw Error('PLY');
 const exact={f:new Float32Array(n*32),xyz:new Float32Array(n*3)};
 for(let i=0;i<n;i++){
  for(let k=0;k<3;k++)exact.xyz[i*3+k]=blob.readFloatLE(header+440*i+4*k);
  for(let k=0;k<32;k++)exact.f[i*32+k]=blob.readFloatLE(header+440*i+244+4*k)
 }
 if(hash(bytes(exact.f))!==feature_sha)throw Error('descriptor');
 unit(exact.f);let web;
 for(const tag of tags){
  const alt=tag.startsWith('F5')||tag.startsWith('F8'),useWeb=tag.startsWith('W');
  if(alt&&teacher!=='sam1')continue;
  if(useWeb&&!web)web=compressed(sc,teacher,n);
  const xyz=useWeb?web.xyz:exact.xyz;
  const revised=tag.startsWith('U0')||tag.startsWith('W11'),latest=revised&&teacher==='sam1';
  const mode=tag.slice(alt||!useWeb&&revised?2:useWeb?1:0).replace(/^(17|11)/,'');
  let latestF=exact.f,fieldPly=ply_sha;
  if(latest){
    const file11=path.resolve(__dirname,'../ply/'+sc+'/sam1.ply'),meta11=file11.replace('.ply','.json');
    if(fs.existsSync(meta11)){
      const mm=JSON.parse(fs.readFileSync(meta11));
      const bb=fs.readFileSync(file11);
      if(mm.n!==n||mm.ply_sha!==hash(bb)||mm.geometry_sha!==keys[key].geometry_sha)throw Error('revised PLY mismatch');
      fieldPly=mm.ply_sha;
      if(useWeb&&mm.ply_sha!==manifest[sc+'-sam1'].plySha)throw Error('updated pack mismatch');
      latestF=new Float32Array(n*32);
      for(let i=0;i<n;i++)for(let k=0;k<32;k++)latestF[32*i+k]=bb.readFloatLE(mm.header+440*i+244+4*k);
      if(hash(bytes(latestF))!==mm.feature_sha)throw Error('revised feature mismatch')
    }else{
      if(useWeb)throw Error('release not ready');
      latestF=load('/dev/shm/gsn11/root/up/features/'+sc+'_U0.bin',Float32Array);fieldPly='U0_'+hash(bytes(latestF))
    }
    unit(latestF)
  }
  const f=alt?unit(load(tmp+'/'+tag.slice(0,2)+'_'+sc+'.bin',Float32Array)):useWeb?web.f:latestF;
  const sha=hash(bytes(f));
  const h=(process.env.HEBB11||'/dev/shm/gsn11/root/history')+'/'+sc+'_'+(process.env.Q11_OWN?teacher:'sam1');
  const kind=mode.replace(/^H[0-9]*/,'')||'co';
  const codes=load(h+'.idx',Uint16Array),W=load(h+'.'+(['cond','bayes','dir'].includes(kind)?kind:'inv'),Uint8Array);
  const A=load(h+'.seeds',Int32Array),V=load(h+'.rates',Uint8Array);
  const begin=performance.now(),net=makePure11({n,xyz,adj,codes,W,A,V,kind},f,process.env.P11_FINAL?'twice':mode),buildMs=performance.now()-begin;
  const ids=[],rows=[],waves=[];
  const replay=Boolean(process.env.P11_REPLAY);
  const ref=replay?JSON.parse(fs.readFileSync(tmp+'/raw/'+key+'_'+tag+'.json')):null;
  if(ref&& (sha!==ref.proof.sha||ref.proof.threshold!==net.stats.threshold||net.stats.low!==ref.proof.low))throw Error('threshold replay');
  const times=[];
  for(const seed of seeds){
   const cpu=process.cpuUsage(),start=performance.now();
   const out=net.predict(seed);
   const ms=performance.now()-start,u=process.cpuUsage(cpu);
   if(out.ids.length&&(seed!==out.ids[0]||out.waves.at(-1)!==out.ids.length))throw Error('result');
   if(ref){
    const r=rows.length;
    if(JSON.stringify(out.waves)!==JSON.stringify(ref.waves[r])||out.blocked!==ref.rows[r][5])throw Error('pulse replay');
   }
   ids.push(bytes(out.ids));rows.push([seed,out.ids.length,ms,(u.user+u.system)/1000,out.waves.length,out.blocked]);waves.push(out.waves)
  }
  if(hash(bytes(f))!==sha)throw Error('non-frozen field');
  const idBytes=Buffer.concat(ids);
  const proof={sc,teacher,tag,n,levels:useWeb?(process.env.P11_SITE==='1'?17:11):0,ply_sha,fieldPly,sha,adjSha,graph:hash(bytes(net.d.relay)),result:hash(idBytes),buildMs,...net.stats};
  if(ref){
   if(ref.proof.result!==proof.result)throw Error('ordered ID mismatch: '+key);
   if(ref.proof.graph!==proof.graph)throw Error('SH graph mismatch: '+key);
   for(let i=0;i<seeds.length;i++){
    const cpu=process.cpuUsage(),start=performance.now(),out=net.predict(seeds[i]);
    const ms=performance.now()-start,u=process.cpuUsage(cpu);
    if(out.blocked!==rows[i][5]||!bytes(out.ids).equals(ids[i])||JSON.stringify(waves[i])!==JSON.stringify(out.waves))throw Error('warm replay');
    times.push([ms,(u.user+u.system)/1000])
   }
   fs.writeFileSync(tmp+'/release/'+key+'_'+tag+'.json',JSON.stringify({proof,rows,times}));
   console.log('matched',key,tag,seeds.length);continue;
  }
  const dest=tmp+'/raw/'+key+'_'+tag;
  fs.writeFileSync(dest+'.bin',idBytes);fs.writeFileSync(dest+'.json',JSON.stringify({proof,rows,waves}));
  console.log(key,tag,net.stats.threshold,Math.round(buildMs),ids.reduce((k,a)=>k+a.length/4,0))
 }
}
const args=process.argv.slice(2);const sc=args.shift();
for(const t of (process.env.P11_TEACHERS||'sam1,sam2,dinov3,radio').split(','))run(sc,t,args);
