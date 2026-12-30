'use strict';
const {makePure11:net}=require('../ray/decode12.js'),m=require('../ray/data10/manifest.json');
const {loadSynapse}=require('./web12.cjs');
function makePure11(d,f,tag){
 const key=d.sc+'-'+d.teacher+'-syn';
 const {style}=m[key];
 const suffix=tag.slice(3),mode=({'':'learned',Fixed:'fixed',Same:'same',Flat:'flat',Posterior:'posterior',Near:'learned',NoSH:'learned',Local:'learned',Dense:'learned'})[suffix];
 if(!mode)throw Error(tag);
 if(suffix==='Local')return require('./plain12.js').makePure11(d,f);
 const link=d.codes?d:loadSynapse(d.sc,d.teacher);
 const extra={disableFar:suffix==='Near',disableSH:suffix==='NoSH'};
 if(suffix==='Dense'){
   const fs=require('node:fs'),h=process.env.R12+'/learn/linked/'+d.sc+'_'+d.teacher;
   extra.W=Uint8Array.from(fs.readFileSync(h+'.aff'))
 }
 return net({...d,...link,...extra},f,mode+'-'+style)
}
module.exports={makePure11};
