// Same-model only. A field-specific, compressed directed heat kernel drives the V12 learned timing policy.
'use strict';
const fs=require('node:fs'),crypto=require('node:crypto');
const make=new Function('makeTime12',fs.readFileSync(__dirname+'/pulse12.js','utf8')+';return makePure11')(require('./time12.js').makeTime12);
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
function load(p,T,sha){const b=fs.readFileSync(p);if(hash(b)!==sha)throw Error('address or synapse hash');return new T(b.buffer,b.byteOffset,b.byteLength/T.BYTES_PER_ELEMENT)}
function makePure11(d,f,tag){
  const [,variant='heat24',mode='learned',style='norm',other,ratio]=tag.split('_');
  const k=d.sc+'_'+d.teacher,h=(process.env.SELF12_ROOT||'/dev/shm/gsn12/self12')+'/'+variant+'/'+k;
  const info=require(h+'.json'),weights=require('../models/time12/'+k+'.json');
  if(info.kind!==variant||info.n!==d.n||info.teacher!==d.teacher||info.scene!==d.sc||
     weights.teacher!==d.teacher||weights.scene!==d.sc||info.feature!==weights.feature_sha)throw Error('model mismatch');
  if(hash(d.xyz)!==weights.xyz_sha||hash(d.adj)!==weights.adj_sha)throw Error('geometry mismatch');
  const W=load(h+'.aff',Uint8Array,info.W),codes=load(h+'.idx',Uint16Array,info.idx);
  if(other){
    const g=process.env.R12+'/learn/'+other+'/'+k,diag=require(g+'.json');
    if(diag.teacher!==info.teacher||diag.scene!==info.scene||diag.idx!==info.idx||diag.feature!==info.feature)throw Error('cannot mix incompatible bases');
    const A=load(g+'.aff',Uint8Array,diag.W),w=Number(ratio||.5);
    for(let j=0;j<W.length;j++)W[j]=Math.round((1-w)*W[j]+w*A[j]);
  }
  const net=make({...d,codes,W,weights},f,mode+'-'+style);
  Object.assign(net.stats,{variant,W:hash(W),address:info.idx,teacher:info.teacher});
  return net;
}
module.exports={makePure11};
