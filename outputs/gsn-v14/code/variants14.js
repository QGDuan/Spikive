'use strict';
const fs=require('node:fs'),a=require('node:assert/strict'),crypto=require('node:crypto'),{loadSynapse}=require('./web12.cjs');
const source=fs.readFileSync(__dirname+'/base13.js','utf8').split('function unpackSynapse12')[0];
const cache=new Map();
const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
function learn(mode){
 let v=source;
 const start=v.indexOf(' function query(seed)'),end=v.indexOf(' const xx=',start);
 if(mode==='base')return require('./base13.js').makePure11;
 if(mode.startsWith("p_"))return require("./pulse14.cjs").build(mode.slice(2),v);
 if(mode.startsWith("r_"))return require("./receiver14.cjs").build(mode.slice(2),v);
 if(mode.startsWith('t_'))return require('./temporal14.cjs').build(mode.slice(2),v);
 if(mode.startsWith('f_'))return require('./feedback14.cjs').build(mode.slice(2),v);
 const query14=require('./query14.cjs').query14;
 v=v.slice(0,start)+' const query=query14({n,codes,W,f,K,valid,adj,dot,threshold,post},'+JSON.stringify(mode)+');\n'+v.slice(end);
 return new Function('query14',v+';return makePure11;')(query14)
}
function makePure11(d,f,tag){
 const [mode,bank]=tag.slice(3).split('__');
 if(!cache.has(mode))cache.set(mode,learn(mode));
 const link=d.codes?d:loadSynapse(d.sc,d.teacher),extra={};
 if(bank){
   const path=(process.env.BANK14||'/dev/shm/gsn14/scale/learn')+'/'+bank+'/'+d.sc+'_'+d.teacher;
   const meta=JSON.parse(fs.readFileSync(path+'.json'));
   a.equal(meta.feature,require('../ray/data10/manifest.json')[d.sc+'-'+d.teacher].featureSha);
   a.equal(meta.teacher,d.teacher);a.equal(meta.scene,d.sc);
   extra.W=new Uint8Array(fs.readFileSync(path+'.aff'));a.equal(hash(extra.W),meta.W);
   const ix=fs.readFileSync(path+'.idx');a.equal(hash(ix),meta.idx);
   if(hash(link.codes)!==meta.idx)extra.codes=new Uint16Array(ix.buffer,ix.byteOffset,ix.length/2).slice();
 }
 if(mode.startsWith('p_')){const k=mode.split('_')[1],tm=JSON.parse(fs.readFileSync(__dirname+'/../models/end14/'+d.sc+'_'+d.teacher+'.json'));
   a.equal(tm.feature,require('../ray/data10/manifest.json')[d.sc+'-'+d.teacher].featureSha);
   extra.read14=tm[k]||tm.sphere;
 }
 return cache.get(mode)({...d,...link,...extra},f,'learned-odds')
}
module.exports={makePure11}
