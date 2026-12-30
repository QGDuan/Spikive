'use strict';
const {build:previous}=require('./feedback14.cjs');
// Match expected membership against nearby cells. Read exactly one query row,
// only at the receiver's first contact. The gate and its upper bound stay fixed.
function receiver14(how,adj,codes,post,W,K,threshold,dot){
 return function(j,x,p){
  let z=0,m=0,second=0;
  const c=codes[j];
  for(let k=0;k<12;k++){
    const id=adj[12*j+k],a=codes[id];if(!a)continue;
    const y=post[a];
    let w=how==='mean'||how==='shunt'?1:how==='contact'?.5+.5*dot(j,id):
      how==='angular'?Math.exp((dot(j,id)-1)/Math.max(1-threshold,.05)):
      how==='mutual'?Math.sqrt(W[a*K+c]*W[c*K+a])/255:
      (W[a*K+c]+W[c*K+a])/(2*255);
    m+=w;z+=w*y;second+=w*y*y
  }
  if(!m)return p;
  const q=z/m,reliability=Math.max(0,1-4*(second/m-q*q));
  let h=how==='shunt'?q-.5:how==='protect'?Math.min(0,q-x):how==='reach'?Math.max(0,q-x):
     how==='edge'?(2*q-1)*reliability:how==='smooth'?(q-x)*reliability:q-x;
  return p/(p+(1-p)*Math.exp(-2*h)||1);
 }
}
function build(mode,src,emit=false){
 const [which,cfg]=mode.split('_');
 const v=previous(cfg,src,true).replace(' const context=task',' const modulate14=receiver14('+JSON.stringify(which)+',adj,codes,post,W,K,threshold,dot); const context=task')
 .replace('       stamp[j]=epoch;', '       cached[j]=modulate14(j,base,cached[j]);stamp[j]=epoch;');
 if(!v.includes('cached[j]=modulate14'))throw Error('injection');
 const body=receiver14.toString()+'\n'+v;
 return emit?body:new Function(body+';return makePure11;')()
}
module.exports={build}
