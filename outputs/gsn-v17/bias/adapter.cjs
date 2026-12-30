'use strict';
/*
 * A signed residual is expressed in membrane units, never in posterior units.
 * With bias17 omitted the same call reproduces the unmodified learned gate.
 * Keep the posterior, decoder weights, feature and quiescent readout unchanged.
 */
function patch(src){
  function edit(a,b){
    if(src.split(a).length!==2)throw Error('bias17 integration mismatch '+a);
    src=src.replace(a,b);
  }
  edit('function makePure11({read14','function makePure11({bias17,read14');
  edit('const memory14=new Float32Array(n);',`
 if(bias17 && (!(bias17 instanceof Int8Array)||bias17.length!==K*K))throw Error('invalid bias17');
 const memory14=new Float32Array(n);`);
  edit('function required(p,cs) {','function required(p,cs,deltaB=0) {');
  edit('const base = bias + prior*(2*p-1) + pair*cs;', 'const base = bias + prior*(2*p-1) + pair*cs + deltaB;');
  edit('function push(j,t,p,cs,ce,sh) {','function push(j,t,p,cs,ce,sh,deltaB=0) {');
  edit('need[j]=required(p,cs);','need[j]=required(p,cs,deltaB);');
  edit('}else state=gate.push(j,t,cached[j],cs,gate.first(j)&&gate.required(cached[j],cs)<0?0:dot(id,j),w/4095);',`
     }else{
       const first17=gate.first(j),deltaB=first17&&bias17?bias17[codes[seed]*K+codes[j]]/32:0;
       state=gate.push(j,t,cached[j],cs,first17&&gate.required(cached[j],cs,deltaB)<0?0:dot(id,j),w/4095,deltaB);
     }`);
  return src;
}
module.exports={patch};
