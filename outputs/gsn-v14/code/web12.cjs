'use strict';
const fs=require('node:fs'),crypto=require('node:crypto'),zlib=require('node:zlib'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.join(__dirname,'../ray'),lib=require(root+'/decode12.js'),manifest=require(root+'/data10/manifest.json');
const {catalog}=JSON.parse(fs.readFileSync(root+'/boot12.js','utf8').slice(12,-1));
const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
let cached;
function read(k){
 const m=manifest[k],buf=Buffer.concat(m.parts.map(f=>fs.readFileSync(root+'/data10/'+f)));
 assert.equal(buf.length,m.packed);assert.equal(hash(buf),m.sha);
 return lib.decodeArrays(m,new Uint8Array(zlib.inflateSync(buf)))
}
function base(sc){
 if(cached?.sc!==sc){
  const base=read(sc+'-gs'),graph=lib.prepare(read(sc+'-geo'),base.order,catalog[sc]);
  cached={sc,base,graph}
 }
 return cached
}
function loadSynapse(sc,t){
 const {base:g}=base(sc),tag=sc+'-'+t+'-syn',m=manifest[tag];
 assert.equal(m.teacher,t);assert.equal(m.featureSha,manifest[sc+'-'+t].featureSha);
 const net=lib.unpackSynapse12(read(tag),m.n,g.order,m);
 assert.equal(hash(net.codes),m.sourceIx);
 return net
}
function load(sc,t,key){
 const {base:g,graph}=base(sc),tag=sc+'-'+t,m=manifest[tag];
 assert.equal(m.teacher,t);assert.equal(m.featureSha,key.feature_sha);
 assert.equal(hash(graph.adj),key.adj);
 const pose=read(tag+'-pose'),picks=lib.posePicks(graph,pose),model=lib.poseModel(g,pose);
 for(let i=0;i<key.coords.length;i++){
  const [v,x,y]=key.coords[i],w=catalog[sc].find(x=>x.view===v).size[0];
  assert.equal(picks[v][y*w+x],key.seeds[i])
 }
 const data=read(tag),rows=lib.vector12(data,m.n,g.order);
 assert.equal(hash(rows.f),hash(lib.features(data,m.n,g.order)));
 return {xyz:model.xyz,dc:model.sh.dc,f:rows.f,synapse:loadSynapse(sc,t)}
}
// For evaluation only. Rebuild the seeds from camera pixels using precisely
// the shipped geometry and the active model's own ray corrections. Deliberately
// avoid opening any predictor, trace, old response or ground-truth archive.
function reconstructKeys(coords,out){
 const result={};
 for(const [sc,points] of Object.entries(coords)){
   assert(/^[a-z0-9]+$/.test(sc));
   const {graph}=base(sc),adj=hash(graph.adj);
   const dst=path.join(out,sc+'.adj');
   const raw=Buffer.from(graph.adj.buffer,graph.adj.byteOffset,graph.adj.byteLength);
   if(fs.existsSync(dst))assert(fs.readFileSync(dst).equals(raw),'physical graph mismatch');
   else fs.writeFileSync(dst,raw);
   for(const t of ['sam1','sam2','dinov3','radio']){
     const meta=JSON.parse(fs.readFileSync(path.join(__dirname,'../ply',sc,t+'.json'),'utf8'));
     const tag=sc+'-'+t;
     assert.equal(meta.teacher,t);assert.equal(meta.scene,sc);assert.equal(meta.n,graph.n);
     assert.equal(manifest[tag].featureSha,meta.feature_sha);assert.equal(manifest[tag+'-pose'].teacher,t);
     const ids=lib.posePicks(graph,read(tag+'-pose'));
     const seeds=points.map(([v,x,y])=>{
       const [width,height]=catalog[sc].find(c=>c.view===v).size;
       assert(Number.isInteger(x)&&Number.isInteger(y)&&x>=0&&x<width&&y>=0&&y<height);
       const id=ids[v][y*width+x];assert(Number.isInteger(id)&&id>=0&&id<graph.n);
       return id
     });
     result[sc+'_'+t]={sc,seeds,coords:points,adj,...meta}
   }
 }
 const target=path.join(out,'keys.json');
 fs.writeFileSync(target+'.part',JSON.stringify(result));fs.renameSync(target+'.part',target)
}
if(require.main===module)reconstructKeys(JSON.parse(fs.readFileSync(0,'utf8')),process.env.P11_TMP);
module.exports={load,loadSynapse};
