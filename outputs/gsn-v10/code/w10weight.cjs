// Repeat the identical production graph on source XYZ and on the displayed XYZ.
// Compare packed weights separately from topology, including long-range camera rings.
'use strict';
const fs=require('fs'),path=require('path'),crypto=require('crypto'),zlib=require('zlib');
const V=path.resolve(__dirname,'..'),base=path.join(V,'ray/data10');
const {prepare,decodeArrays,poseModel,makeTeacher}=require('../ray/decode9.js');
const manifest=require('../ray/data10/manifest.json'),cameras=require('../ray/cameras9.json');
const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
function get(tag){
 const m=manifest[tag],buf=Buffer.concat(m.parts.map(k=>fs.readFileSync(path.join(base,k))));
 if(hash(buf)!==m.sha)throw Error(tag);
 return decodeArrays(m,zlib.inflateSync(buf))
}
function original(sc,t){
 const f=path.join(V,'ply',sc,t+'.ply'),buf=fs.readFileSync(f);
 const meta=manifest[sc+'-'+t],start=buf.indexOf('end_header\n')+11;
 if(hash(buf)!==meta.plySha||buf.length!==start+meta.n*440)throw Error('PLY');
 const xyz=new Float32Array(meta.n*3);
 for(let i=0;i<meta.n;i++)for(let k=0;k<3;k++)xyz[3*i+k]=buf.readFloatLE(start+i*440+4*k);
 return xyz
}
function digest(n,x,row){
 const h=new Uint32Array(n+3);h[0]=n;h[1]=x.length;
 if(row)h.set(row,2);else for(let k=0;k<=n;k++)h[2+k]=12*k;
 return crypto.createHash('sha256').update(h).update(x).digest('hex')
}
function compare(a,b){
 if(a.length!==b.length)throw Error('length');
 let differing=0,total=0,max=0;
 for(let i=0;i<a.length;i++){
  if((a[i]>>>12)!==(b[i]>>>12))throw Error('topology');
  const z=Math.abs((a[i]&4095)-(b[i]&4095));differing+=+(z!==0);total+=z;max=Math.max(max,z)
 }
 return {edges:a.length,different_weights:differing,total_abs_codes:total,mean_abs:total/a.length/4095,max_abs:max/4095}
}
function run(sc,t,g,common){
 const tag=sc+'-'+t,m=manifest[tag],patch=get(tag+'-pose'),d=get(tag);
 const truth=JSON.parse(fs.readFileSync(path.join(V,'models/general10/proof',sc+'_'+t+'_'+m.candidate+'_sh_safe.json')));
 common.policy=m.graph;common.calibration=m.calibration;
 common.xyz=original(sc,t);
 const native=makeTeacher(common,d).d;
 common.xyz=poseModel(g,patch).xyz;
 const active=makeTeacher(common,d).d;
 if(hash(native.row)!==hash(active.row))throw Error('row');
 for(const kind of ['local','relay']){
  const exact=digest(m.n,native[kind],kind==='relay'?native.row:null)===truth[kind==='relay'?'hybrid':'local'];
  const row={scene:sc,teacher:t,kind,exact_source_graph:+exact,identical_targets:1,...compare(native[kind],active[kind])};
  console.log(JSON.stringify(row))
 }
}
for(const sc of process.argv.length>2?process.argv.slice(2):Object.keys(cameras)){
 const g=get(sc+'-gs'),common=prepare(get(sc+'-geo'),g.order,cameras[sc]);
 for(const t of ['sam1','sam2','dinov3','radio'])run(sc,t,g,common)
}
