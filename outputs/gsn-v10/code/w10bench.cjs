'use strict';
const fs=require('fs'),path=require('path'),zlib=require('zlib'),crypto=require('crypto');
const tmp=process.env.W10_TMP||'/dev/shm/gsn10/ray',root=path.resolve(__dirname,'..');
const {prepare,decodeArrays,decodeModel,makeTeacher,poseModel,posePicks,synapse}=require(process.env.W10_WORKER||path.join(root,'ray/decode9.js'));
const cameras=require('../ray/cameras9.json'),tasks=JSON.parse(fs.readFileSync(tmp+'/tasks.json'));
const target=tmp+'/ids';
fs.mkdirSync(target,{recursive:true});
function hash(x){return crypto.createHash('sha256').update(x).digest('hex')}
const fromSite=process.env.W10_SITE;
const manifest=fromSite?JSON.parse(fs.readFileSync(root+'/ray/data10/manifest.json')):null;
function get(folder,tag){
 const base=fromSite?root+'/ray/data10/':tmp+'/'+folder+'/';
 const m=manifest?manifest[tag]:JSON.parse(fs.readFileSync(base+tag+'.json'));
 const bytes=Buffer.concat(m.parts.map(p=>fs.readFileSync(base+p)));
 if(bytes.length!==m.packed||hash(bytes)!==m.sha)throw Error(tag+' checksum');
 return decodeArrays(m,zlib.inflateSync(bytes));
}
function digest(n,data,row){
 const header=new Uint32Array(n+3);header[0]=n;header[1]=data.length;
 if(row)header.set(row,2);else for(let k=0;k<=n;k++)header[2+k]=12*k;
 return hash(Buffer.concat([Buffer.from(header.buffer),Buffer.from(data.buffer,data.byteOffset,data.byteLength)]))
}
for(const sc of (process.argv.length>2?process.argv.slice(2):Object.keys(cameras))){
 const render=process.env.W10_GEOMETRY||'v8',type=process.env.W10_MODEL||'native';
 const g=get(render,sc+'-gs'),geo=get('graph',sc+'-geo');
 if(!fromSite&&process.env.W10_PICK==='rgb')Object.assign(geo,get(render,sc+'-rays'));
 const model=decodeModel(g),common=prepare(geo,g.order,cameras[sc]);
 common.xyz=process.env.W10_EXACT_GEO?new Float32Array(Uint8Array.from(fs.readFileSync(tmp+'/v8/'+sc+'-full-xyz')).buffer):model.xyz;
 common.policy=process.env.W10_POLICY||(manifest&&manifest[sc+'-sam1'].graph)||'I';
 common.calibration=process.env.W10_CALIBRATION||(manifest&&manifest[sc+'-sam1'].calibration)||'base';
 const {n}=common;
 for(const t of ['sam1','sam2','dinov3','radio']){
  const d=get(type,sc+'-'+t),key=sc+'_'+t;
  const independent=(manifest&&manifest[sc+'-'+t+'-pose'])||process.env.W10_PATCH;
  const patch=independent?get('delta',sc+'-'+t+(fromSite?'-pose':'')):null;
  const points=patch?poseModel(g,patch):model,picks=patch?posePicks(common,patch):common.picks;
  if(!process.env.W10_EXACT_GEO)common.xyz=points.xyz;
  let raw;
  const precision=process.env.W10_PRECISION;
  if(precision){
   const ply=fs.readFileSync(path.join(root,'ply',sc,t+'.ply'));
   const start=ply.indexOf('end_header\n')+11;
   if(!manifest||hash(ply)!==manifest[sc+'-'+t].plySha||ply.length!==start+n*440)throw Error('source PLY mismatch');
   function fields(begin,width){
    const out=new Float32Array(n*width);
    for(let i=0;i<n;i++)for(let k=0;k<width;k++)out[i*width+k]=ply.readFloatLE(start+440*i+4*(k+begin));
    return out
   }
   if(precision.includes('x'))common.xyz=fields(0,3);
   if(precision.includes('f'))raw=fields(61,32)
  }
  if(process.env.W10_RAW_INPUT)raw=new Float32Array(Uint8Array.from(fs.readFileSync(tmp+'/full-'+key)).buffer);
  const start=performance.now(),net=makeTeacher(common,d,raw),loadMs=performance.now()-start;
  if(process.env.W10_REQUIRE_SIMD&&!net.accelerator)throw Error('SIMD unavailable');
  const proof={scene:sc,teacher:t,n,engine:net.accelerator?'simd':'js',local:digest(n,net.d.local),relay:digest(n,net.d.relay,net.d.row),loadMs};
  const queries=tasks[sc],parts=[],timing=[],paired=[];
  const js=process.env.W10_DUAL?makeTeacher(common,d,raw,false):null;
  if(js)for(const k of ['sums','mass','dictionary','tokens','relay','row'])if(hash(js.d[k])!==hash(net.d[k]))throw Error('prepare mismatch '+k);
  const query=engine=>{
   const cpu=process.cpuUsage(),begin=performance.now(),out=engine.predict(seed);
   const ms=performance.now()-begin,usage=process.cpuUsage(cpu);
   return {out,ms,usage}
  };
  let seed;
  for(const q of queries){
   const w=cameras[sc].find(c=>c.view===q.src).size[0];
   seed=process.env.W10_PICK==='rgb'?picks[q.src][q.x+q.y*w]:q[t];
   const first=js&&(timing.length&1)?query(js):null;
   const {out,ms,usage}=query(net),{ids,waves,blocked}=out;
   if(js){
    const ref=first||query(js);
    if(out.blocked!==ref.out.blocked||JSON.stringify(out.waves)!==JSON.stringify(ref.out.waves)||hash(out.ids)!==hash(ref.out.ids))throw Error('JS/SIMD mismatch');
    paired.push([ms,ref.ms,(usage.user+usage.system)*.001,(ref.usage.user+ref.usage.system)*.001])
   }
   if(ids.length&&(waves.at(-1)!==ids.length||ids[0]!==seed))throw Error('invalid response');
   if(ids.length){
    const z=synapse(net,points.xyz,seed,out);
    if(!z.sh.every(Number.isFinite)||z.directions.length!==z.weights.length*3)throw Error('SH')
   }
   parts.push(Buffer.from(ids.buffer));timing.push([seed,ids.length,ms,(usage.user+usage.system)*.001,waves.length,blocked,out.anchorMs||0,out.propagateMs||0]);
  }
  const dest=path.join(target,key+'_'+(process.env.W10_TAG||'I'));
  fs.writeFileSync(dest+'.bin',Buffer.concat(parts));fs.writeFileSync(dest+'.json',JSON.stringify({proof,timing,paired}));
  console.log(sc,t,'load',loadMs.toFixed(1),'ms','total points',net.n,queries.length)
 }
}
