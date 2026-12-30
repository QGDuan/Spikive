'use strict';
const {loadSynapse}=require('./web12.cjs');
module.exports={makePure11(d,f,tag){
 if(!/^W14[A-E]$/.test(tag))throw Error(tag);
 const link=d.codes?d:loadSynapse(d.sc,d.teacher);
 const lib=require(process.env.R12+'/'+tag.slice(3)+'/ray/decode12.js');
 return lib.makePure11({...d,...link},f,'learned-odds')
}};
