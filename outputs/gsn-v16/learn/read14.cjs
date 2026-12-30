'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const base=path.resolve(__dirname,'../../gsn-v14');
const sha=a=>crypto.createHash('sha256').update(a).digest('hex');
const load=require(base+'/code/web12.cjs').loadSynapse;
const [dst,sc,...models]=process.argv.slice(2);
for(const t of models){
  const tag=sc+'_'+t;
  const info=JSON.parse(fs.readFileSync(base+'/models/scale14/'+tag+'.json'));
  const {codes,W}=load(sc,t);
  assert.equal(sha(codes),info.idx);assert.equal(sha(W),info.W);
  fs.writeFileSync(dst+'/'+tag+'.idx',codes);
  fs.writeFileSync(dst+'/'+tag+'.gain',W);
}
