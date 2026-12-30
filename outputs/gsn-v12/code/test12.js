const fs=require('node:fs'),path=require('node:path');
globalThis.makeTime12=require('./time12.js').makeTime12;
const make=new Function(fs.readFileSync(__dirname+'/pulse12.js','utf8')+';return makePure11')();
function load(p,T){const b=fs.readFileSync(p);return new T(b.buffer,b.byteOffset,b.byteLength/T.BYTES_PER_ELEMENT)}
function makePure11(d,f,tag){
 let [prefix,kind,mode,style]=tag.split('_');
 const k=d.sc+'_'+d.teacher,h=process.env.R12+'/learn/'+kind+'/'+k;
 const W=load(h+'.aff',Uint8Array),codes=load(h+'.idx',Uint16Array),weights=require('../models/time12/'+k+'.json');
 return make({...d,codes,W,weights},f,(mode||'learned')+'-'+(style||'norm'))
}
module.exports={makePure11};
