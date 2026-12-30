'use strict';
// Diagnostics only. Original propagation code is untouched. The parent checks
// every ordered result against the independently sealed blind inference ledger.
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const root=process.argv[2],original=path.resolve(__dirname,'../../gsn-v14/ray/decode12.js');
let code=fs.readFileSync(original,'utf8');
function edit(a,b){assert.equal(code.split(a).length,2,a);code=code.replace(a,b)}
edit('const memory14=new Float32Array(n);','const trace=new Uint8Array(n);const memory14=new Float32Array(n);');
edit('coreEpoch14[seed]=epoch;', 'trace[seed]=6;coreEpoch14[seed]=epoch;');
edit('if(!valid[j]){invalid++;','if(!valid[j]){trace[j]=7;invalid++;');
edit('if(state<0){done[j]=epoch;','if(state<0){trace[j]=1;done[j]=epoch;');
edit('if(!state)continue;', 'if(!state){trace[j]=2;continue} trace[j]=state===1?3:4;');
edit('if(done[j]===epoch)stopped14++;else wait14++;','trace[j]=5;if(done[j]===epoch)stopped14++;else wait14++;');
edit('return {n,d:{row,relay:local','return {trace,n,d:{row,relay:local');
const patched={exports:{}},viewer={exports:{}};
new Function('module',code)(patched);
new Function('module','require','__dirname',fs.readFileSync(__dirname+'/field16.cjs','utf8'))(viewer,k=>k===original?patched.exports:require(k),__dirname);
const {field,sha}=viewer.exports,f=field(root);
for(const tag of Object.keys(f.m.methods)){
  const {net,predict,validate}=f.make(f.m.methods[tag]),fd=fs.openSync(root+'/'+tag+'.states','w');
  const checks=[];
  for(const q of f.m.rows){
     net.trace.fill(0);
     const out=predict(q.seed);
     checks.push(sha(out.ids));fs.writeFileSync(fd,net.trace)
  }
  validate();fs.closeSync(fd);fs.writeFileSync(root+'/'+tag+'.checks',JSON.stringify(checks))
}
