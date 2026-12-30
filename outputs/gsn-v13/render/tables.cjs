'use strict';
const {ray,cfg,sha}=require('./scene.cjs'),fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),assert=require('node:assert/strict');
const dec=[require(ray+'/decode12.js'),require(process.env.T13+'/new/decode12.js')];
function read(name){
 const m=cfg.packs[name],a=Buffer.concat(m.parts.map(p=>fs.readFileSync(ray+'/data10/'+p)));
 assert.equal(sha(a),m.sha);return dec[0].decodeArrays(m,new Uint8Array(zlib.inflateSync(a)))
}
let rows=[];
for(const sc of Object.keys(cfg.catalog)){
 const g=read(sc+'-gs');
 for(const t of ['sam1','sam2','dinov3','radio']){
  const patch=read(sc+'-'+t+'-pose'),results=[],wall=[];
  for(const i of rows.length%2?[0,1]:[1,0]){
   const start=performance.now();
   const {xyz,rgb,opacity,tangent,sh}=dec[i].poseModel(g,patch);
   wall[i]=performance.now()-start;
   results[i]=[xyz,rgb,opacity,tangent,sh.dc,sh.books,sh.codes].map(sha)
  }
  assert.deepEqual(results[0],results[1]);
  rows.push({sc,t,n:g.order.length,old:wall[0],new:wall[1],sha:results[0]});
  console.log(sc,t,wall.map(Math.round))
 }
}
fs.writeFileSync('metrics/geometry.json',JSON.stringify(rows,null,1))
