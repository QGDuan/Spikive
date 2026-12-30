'use strict';
// Retain the original event loop and its exact history-dependent queue.
// New learned current is absent at M=0 and approaches the fitted asymptote as M grows.
function patch(original,diagnose=false,parts=[],overlap=null){
  let s=require('../../gsn-v17/bias/adapter.cjs').patch(original);
  const edit=(a,b)=>{if(s.split(a).length!==2)throw Error('patch target '+a);s=s.replace(a,b)};
  edit('function makePure11({bias17,','function makePure11({release17,bias17,');
  edit('function required(p,cs,deltaB=0) {','function required(p,cs,deltaB=0,deltaG=0) {');
  edit('return base>=0 ? 0 : base+gain>0 ? -base/(base+gain) : -1;',`
    const ceiling=base+Math.max(0,gain+deltaG);
    return base>=0 ? 0 : ceiling>0 ? -base/ceiling : -1;`);
  edit('function push(j,t,p,cs,ce,sh,deltaB=0) {','function push(j,t,p,cs,ce,sh,deltaB=0,deltaG=0) {');
  edit('need[j]=required(p,cs,deltaB);','need[j]=required(p,cs,deltaB,deltaG);');
  edit('state=gate.push(j,t,cached[j],cs,first17&&gate.required(cached[j],cs,deltaB)<0?0:dot(id,j),w/4095,deltaB);',`
       const deltaG=first17&&release17?release17[codes[seed]*K+codes[j]]/32:0;
       state=gate.push(j,t,cached[j],cs,first17&&gate.required(cached[j],cs,deltaB,deltaG)<0?0:dot(id,j),w/4095,deltaB,deltaG);`);
  const arch=require('./route18.cjs');
  arch.configure(edit,parts)
  if(overlap){
     const mult=parts.includes('bypass')?'syn(i,j)':parts.includes('agreement')?'Math.sqrt(syn(i,j)*syn(j,i))':'0';
     edit('function compile(i){','function transmit18(i,j,k,w){const c=arch.overlap[k]/4095;return Math.round(w*(c+(1-c)*('+mult+')))} function compile(i){')
     edit('local[row[i]+k]=(j<<12)|w','local[row[i]+k]=(j<<12)|transmit18(i,j,i*12+k,w)');
     edit('local[k]=(j<<12)|w;',`
      let h=0;while(h<12&&adj[12*j+h]!==i)h++;
      if(h===12)throw Error("reverse edge");
      local[k]=(j<<12)|transmit18(i,j,j*12+h,w);`);
  }
  if(diagnose)require('./probe18.cjs').instrument(edit)
  const mod={exports:{}};new Function('module','arch',s)(mod,{...arch,parts,overlap});return mod.exports;
}
module.exports={patch}
