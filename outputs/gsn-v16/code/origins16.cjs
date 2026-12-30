'use strict';
// Extract training parameters only. Do not invoke a decoder or read click outcomes.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const v=process.env.V,path0=v+'/code/web12.cjs',R=process.env.R+'/stage';
const lib={exports:{}};
new Function('module','__dirname','require',fs.readFileSync(path0,'utf8')+'\nmodule.exports={base,loadSynapse};')(lib,path.dirname(path0),require);
const {base,loadSynapse}=lib.exports;
function sha(a){return crypto.createHash('sha256').update(a).digest('hex')}
for(const sc of process.argv.slice(2)){
 const adj=base(sc).graph.adj;
 fs.writeFileSync(R+'/'+sc+'.adj',adj);
 for(const t of ['sam1','sam2','dinov3','radio']){
  const tag=sc+'_'+t;
  const {codes,W,weights,read14}=loadSynapse(sc,t);
  const a=require(v+'/models/scale14/'+tag+'.json'),b=require(v+'/models/time12/'+tag+'.json');
  assert.equal(sha(codes),a.idx);assert.equal(sha(W),a.W);assert.equal(sha(adj),b.adj_sha);
  const dst=R+'/'+tag;
  fs.writeFileSync(dst+'.c',codes);fs.writeFileSync(dst+'.w',W);
  fs.writeFileSync(dst+'.part',JSON.stringify({weights,read14,idx:a.idx,W:a.W,adj:b.adj_sha,feature:a.feature}));
  fs.renameSync(dst+'.part',dst+'.json')
 }
 console.log('ok',sc,adj.length/12)
}
