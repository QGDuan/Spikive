'use strict';
// Retain the original event loop and its exact history-dependent queue.
// New learned current is absent at M=0 and approaches the fitted asymptote as M grows.
function patch(original,diagnose=false,parts=[]){
  let s=require('../bias/adapter.cjs').patch(original);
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
  // Diagnostic intervention. Preserve the original current up through M=1 and then
  // extend along its tangent without an asymptote. No new path or postprocessing.
  if(parts.includes('unbound'))edit('const ceiling=base+Math.max(0,gain+deltaG);',`
    const amplitude=Math.max(0,gain+deltaG);
    if(amplitude>0&&base<-.5*amplitude)return -4*base/amplitude-1;
    const ceiling=base+amplitude;`);
  // The rank of the effective footprint under the fitted population measures scale.
  const scale=parts.find(k=>['scale','rank','mix','blend'].includes(k));
  if(scale){
    edit('function begin() {','let footprint=0; function begin(z) { footprint=z;');
    edit('=context(seed);gate.begin();','=context(seed);gate.begin(z);');
    const relative=(scale==='scale'||scale==='mix')?'(1-footprint)/Math.max(1e-12,footprint)':'2*(1-footprint)';
    edit('const ceiling=base+Math.max(0,gain+deltaG);',`
       const amplitude=Math.max(0,gain+deltaG*${['mix','blend'].includes(scale)?'(1-footprint)':'1'});
       const lambda=${relative};
       if(amplitude>0 && base<-.5*amplitude){
          const y=-2*base/amplitude-1;
          return y*lambda>=1?-1:1+2*y/(1-lambda*y)
       }
       const ceiling=base+amplitude;`);
  }
  if(diagnose)require('./probe17.cjs').instrument(edit);
  const mod={exports:{}};new Function('module',s)(mod);return mod.exports;
}
module.exports={patch}
