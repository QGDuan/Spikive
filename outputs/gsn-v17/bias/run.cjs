'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {patch}=require('./adapter.cjs');
const base=path.resolve(__dirname,'../../gsn-v16/code');
const lib=path.resolve(base,'../../gsn-v14/ray/decode12.js');
const mod={exports:{}};
new Function('module',patch(fs.readFileSync(lib,'utf8')))(mod);
let source=fs.readFileSync(path.join(base,'field16.cjs'),'utf8');
function edit(a,b){assert.equal(source.split(a).length,2,a);source=source.replace(a,b)}
edit('function make(method){','function make(method,tag){');
edit('validate}=make(method);','validate}=make(method,tag);');
edit('const net=(joint?mixed:native).makePure11({n,',`
   const bias17=tag==='B00'?undefined:get(dir+'/'+tag+'.i8',Int8Array);
   if(bias17)assert.equal(sha(bias17),m.deltas[tag]);
   const net=(tag==='BN'?native:mod).makePure11({bias17,n,`.replace("tag==='B00'?","tag==='B00'||tag==='BN'?"));
new Function('module','require','__dirname','mod',source)(module,require,base,mod.exports);
