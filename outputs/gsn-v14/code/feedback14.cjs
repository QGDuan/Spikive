'use strict';
const {task}=require('./temporal14.cjs'),{query14}=require('./query14.cjs');
function build(mode,src,emit=false){
 const [q,how,sh]=mode.split('-');
 if(q!=='base'){
  const start=src.indexOf(' function query(seed)'),end=src.indexOf(' const xx=',start);
  src=src.slice(0,start)+' const query=query14({n,codes,W,f,K,valid,adj,dot,threshold,post},'+JSON.stringify(q)+');\n'+src.slice(end);
 }
 const which={
   preserve:'(1-2*cut)*(Math.max(0,1-2*z)-Math.max(0,2*z-1)*(1-u))',
   signed:'(1-2*cut)*(1-z-u)',
   contrast:'(1-2*cut)*(1-2*z)*(1-u)',
   shrink:'(1-2*cut)*(1-2*z)*(1-z)*Math.min(1,2*base)',
   trim:'(1-2*cut)*(1-2*z)*(1-unc)*(1-unc)',
   cap:'(1-2*cut)*Math.max(0,1-2*z)*Math.min(1,2*base)',
   native:'0',volume:'(1-2*cut)*(1-2*z)',tail:'(1-2*cut)*(1-z)*(1-z)',
   softer:'(1-2*cut)*(1-2*z)*(1-z)',local:'(1-2*cut)*(1-2*z)*(1-unc)',
   agree:'(1-2*cut)*(1-2*z)*Math.min(1,2*W[K*codes[j]+codes[seed]]/255)',
   soft:'(1-2*cut)*(1-2*z)*Math.max(0,1-2*Math.abs(base-.5))',
   odds:'(1-2*cut)*(1-2*z)*Math.min(1,2*base)',
   harm:'(1-2*cut)*(1-2*z)*(2*base)',
   lower:'(1-2*cut)*(1-2*z)*u',
   peek:'(1-2*cut)*(1-2*z)*(1-u)'
 }[how];
 if(!which)throw Error(mode);
 if(sh==='cubic'){
  src=src.replace('  for(let k=0;k<12;k++){\n   const j=adj[12*i+k],x=xx',`  function sh3(x,y,z){
   let num=0,den=0;
   for(let l=0;l<12;l++){
    const v=1+x*xx[l]+y*yy[l]+z*zz[l],w=v*v*v;
    num+=w*sim[l];den+=w
   }
   return den>0?num/den:0
  }
  for(let k=0;k<12;k++){
   const j=adj[12*i+k],x=xx`).replace(/\(q0\+x\*qx\+y\*qy\+z\*qz\)\/\(12\+x\*dx\+y\*dy\+z\*dz(\|\|1)?\)/g,'sh3(x,y,z)');
  if(!src.includes('function sh3'))throw Error('sh3');
 }
 const init=' const context=task({n,codes,W,K}); const pLift=(a,x)=>a/(a+(1-a)*Math.exp(-x)||1);';
 const inject=src.replace(' function predict(seed){\n  if(seed<0)',init+' function predict(seed){\n  if(seed<0)')
    .replace('query(seed);gate.begin();','query(seed);const {z,u:unc,cut}=context(seed);gate.begin();')
    .replace('cached[j]=.75*score+.25*u;', 'const p=.75*score+.25*u;cached[j]=pLift(p,'+which+');');
 if(!inject.includes('const context=task'))throw Error('missed injection');
 if(emit)return task.toString()+'\n'+(q==='base'?'':query14.toString())+'\n'+inject;
 return new Function('query14','task',inject+';return makePure11;')(query14,task)
}
module.exports={build}
