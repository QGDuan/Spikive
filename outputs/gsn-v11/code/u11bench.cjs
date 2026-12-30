'use strict';
const crypto=require('node:crypto'),fs=require('node:fs'),tmp=process.env.P11_TMP,keys=require(tmp+'/keys.json');
const ops={32:require('./u11core.js').makePure11,256:require('./u11wide.js').makePure11}
function bytes(a){return Buffer.from(a.buffer,a.byteOffset,a.byteLength)}
const hash=x=>crypto.createHash('sha256').update(x).digest('hex')
function load(file,T){
 const b=fs.readFileSync(file);
 return new T(b.buffer,b.byteOffset,b.byteLength/T.BYTES_PER_ELEMENT)
}
function run(sc,fields){
 const teacher='sam1',key=sc+'_'+teacher,{n,path:file,header,seeds,ply_sha,adj:adjSha}=keys[key];
 const adj=load(tmp+'/'+sc+'.adj',Uint32Array);
 if(hash(bytes(adj))!==adjSha)throw Error('adj');
 const blob=fs.readFileSync(require('node:path').resolve(__dirname,'../../gsn-v10/ply',file));
 if(hash(blob)!==ply_sha)throw Error('PLY');
 const xyz=new Float32Array(n*3);
 for(let i=0;i<n;i++)for(let j=0;j<3;j++)xyz[3*i+j]=blob.readFloatLE(header+440*i+4*j);
 for(const field of fields){
  const f=load(tmp+'/features/'+sc+'_'+field+'.bin',Float32Array),D=f.length/n;
  const sha=hash(bytes(f));
  if(!ops[D])throw Error('dimension');
  for(const mode of (process.env.U11_MODE||'fixed,adaptive').split(',')){
   const tag=field+'_'+mode,start=performance.now(),net=ops[D]({n,xyz,adj},f,mode==='bi'?'twice':mode),buildMs=performance.now()-start;
   const ids=[],rows=[],waves=[];
   for(const seed of seeds){
    const cpu=process.cpuUsage(),start=performance.now();
    const out=net.predict(seed);
    const ms=performance.now()-start,u=process.cpuUsage(cpu);
    if(out.ids.length&&(seed!==out.ids[0]||out.waves.at(-1)!==out.ids.length))throw Error('result')
    ids.push(bytes(out.ids));rows.push([seed,out.ids.length,ms,(u.user+u.system)/1000,out.waves.length,out.blocked]);waves.push(out.waves)
   }
   if(hash(bytes(f))!==sha)throw Error('non-frozen field');
   const result=Buffer.concat(ids),proof={sc,teacher,tag,n,dimension:D,ply_sha,sha,adjSha,result:hash(result),buildMs,...net.stats};
   const dest=tmp+'/raw/'+key+'_'+tag;
   fs.writeFileSync(dest+'.bin',result);fs.writeFileSync(dest+'.json',JSON.stringify({proof,rows,waves}));
   console.log(sc,tag,net.stats.threshold,Math.round(buildMs),ids.reduce((k,a)=>k+a.length/4,0))
  }
 }
}
run(process.argv[2],process.argv.slice(3))
