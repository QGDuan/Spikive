'use strict';
const fs=require('node:fs'),a=require('node:assert/strict'),hash=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const {makePure11}=require('../ray/decode12.js'),manifest=require('../ray/data10/manifest.json');
const {loadSynapse}=require('./web12.cjs');
exports.makePure11=(d,f,tag)=>{
 const name=tag.slice(3),base=process.env.BANK13||process.env.R12+'/learn',p=base+'/'+name+'/'+d.sc+'_'+d.teacher;
 const link=d.codes?d:loadSynapse(d.sc,d.teacher);
 const trace=JSON.parse(fs.readFileSync(p+'.json')), m=manifest[d.sc+'-'+d.teacher];
 a.equal(trace.feature,m.featureSha);a.equal(trace.teacher,d.teacher);a.equal(trace.scene,d.sc);
 const raw=fs.readFileSync(p+'.aff'),W=new Uint8Array(raw),ix=fs.readFileSync(p+'.idx'),codes=Uint16Array.from(new Uint16Array(ix.buffer,ix.byteOffset,ix.length/2));
 a.equal(hash(raw),trace.W);a.equal(hash(ix),trace.idx);
 return makePure11({...d,...link,codes,W,weights:trace.time||link.weights},f,'learned-odds')
}
