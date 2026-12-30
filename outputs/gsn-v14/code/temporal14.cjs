'use strict';
// Estimate a soft support size and reliability using only the source field.
// The objective of the source-specific operating point is expected Dice.
function task({n,codes,W,K}){
 const masses=new Float64Array(K),sums=new Float64Array(K),thresholds=new Float64Array(K),unc=new Float64Array(K);
 for(let i=0;i<n;i++)masses[codes[i]]++;
 masses[0]=0;
 for(let i=1;i<K;i++){
    let a=0,b=0;
    for(let j=1,k=K*i;j<K;j++){const w=W[k+j]/255;a+=w*masses[j];b+=w*w*masses[j]}
    sums[i]=b;unc[i]=a?1-b/a:0
 }
 let total=0;for(let i=1;i<K;i++)total+=masses[i];
 const ids=Array.from({length:K-1},(_,i)=>i+1).sort((a,b)=>sums[a]-sums[b]);let m=0;
 for(const id of ids){thresholds[id]=(m+.5*masses[id])/(total||1);m+=masses[id]}
 const bins=new Float64Array(256);
 return function(seed){
    const c=codes[seed],p=c*K;bins.fill(0);let area=0;
    for(let j=1;j<K;j++){const w=W[p+j];if(w){bins[w]+=masses[j];area+=masses[j]*w/255}}
    let cut=0,v=0,tp=0;
    for(let i=255;i>=1;i--){
      if(i/255<cut)break;
      tp+=bins[i]*i/255;v+=bins[i];if(v>0)cut=tp/(area+v)
    }
    const z=thresholds[c],u=unc[c];
    return {z,u,cut}
 }
}
function build(mode,src){
 const which={
   dice:'pLift(p, (1-2*cut)*2)',
   wide:'pLift(p, z*(1-2*cut))',
   sharp:'pLift(p, 2*z-1)',
   extend:'pLift(p, (2*z-1)*u)',
   protect:'pLift(p,(1-2*cut)*(2*z-1))',
   restore:'pLift(p,(1-2*cut)*z*z*2)',
   keep:'pLift(p,(1-2*cut)*(1-z))',
   linear:'(p+base)/2',
   smooth:'p+(u*(base-p))',
   asymmetric:'p+Math.max(0,base-p)*z',
   bound:'p+(z-.5)*(base-p)',
   narrow:'pLift(p, (1-2*cut)*(1-2*z))',
   calibrate:'pLift(p, (1-2*cut)*(1-2*u))'
 }[mode];
 if(!which)throw Error(mode);
 const init=' const context=task({n,codes,W,K}); const pLift=(a,x)=>a/(a+(1-a)*Math.exp(-x)||1);';
 const inject=src.replace(' function predict(seed){\n  if(seed<0)',init+' function predict(seed){\n  if(seed<0)')
    .replace('query(seed);gate.begin();','query(seed);const {z,u:unc,cut}=context(seed);gate.begin();')
    .replace('cached[j]=.75*score+.25*u;', 'const p=.75*score+.25*u;cached[j]='+which.replace(/\bu\b/g,'unc')+';');
 if(!inject.includes('const context=task'))throw Error('missed injection');
 return new Function('task',inject+';return makePure11;')(task);
}
module.exports={build,task}
