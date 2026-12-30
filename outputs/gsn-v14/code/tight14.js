const lib=require('./base13.js');
const {loadSynapse}=require('./web12.cjs');
module.exports={makePure11(d,f){
 const link=d.codes?d:loadSynapse(d.sc,d.teacher);
 const a=require('../models/tight14/'+d.sc+'_'+d.teacher+'.json');
 require('node:assert/strict').equal(a.feature,require('../ray/data10/manifest.json')[d.sc+'-'+d.teacher].featureSha);
 return lib.makePure11({...d,...link,weights:a.w},f,'learned-odds')
}};
