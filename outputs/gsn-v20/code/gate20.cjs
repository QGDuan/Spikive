'use strict';
// Retain the original event loop and its exact history-dependent queue.
// New learned current is absent at M=0 and approaches the fitted asymptote as M grows.
function patch(original,diagnose=false,parts=[],overlap=null,model=null){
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
  const arch=require('../../gsn-v18/code/route18.cjs');
  arch.configure(edit,parts)
  // Distinguish a sender's contact probability from a prompt's class evidence.
  // The seed-conditioned score and its scale were trained with the original evidence.
  if(parts.includes('separate')){
     edit('function makePure11({release17,','function makePure11({evidence,release17,');
     edit('const context=task({n,codes,W,K});','const context=task({n,codes,W:evidence,K});');
     edit('const query=query14({n,codes,W,f,','const query=query14({n,codes,W:evidence,f,');
     edit('const source=W[codes[seed]*K+codes[j]]/255;', 'const source=evidence[codes[seed]*K+codes[j]]/255;')
  }
  if(parts.includes('offset')){
     // Keep the previous seed lift fixed. The new signed offset enters only the membrane.
     edit('function makePure11({','function makePure11({anchorBias,');
     edit('b=bias17[idx]/32','b=anchorBias[idx]/32')
  }
  if(parts.includes('jfeature')){
     if(!parts.includes('stopmask'))throw Error('support mask missing');
     edit('function makePure11({','function makePure11({jfeature,stopmask,');
     edit('const first17=gate.first(j),deltaB=', 'const first17=gate.first(j),dep19=first17&&stopmask[codes[seed]*K+codes[j]]?jfeature[codes[j]]*cs:0,deltaB=');
     const k=parts.includes('current')?'release17':'bias17';
     const key='='+k+'[codes[seed]*K+codes[j]]/32:0;';
     const word=key.slice(1);
     const expr='first17&&'+k+'?'+word.slice(0,-1);
     edit(expr,'('+expr+')+dep19');
  }
  if(parts.includes('shrink')||parts.includes('spreadTrust')){
     if(!parts.includes('offset'))throw Error('missing anchors');
     edit('function makePure11({','function makePure11({anchorGain,');
     const tau=parts.includes('shrink')?'1-z':'1-unc';
     edit('const first17=gate.first(j),', 'const first17=gate.first(j),pair19=codes[seed]*K+codes[j],tau19='+tau+',');
     if(parts.includes('jfeature'))edit('cs:0,deltaB=', 'cs:0,rawB=');
     else edit(',deltaB=first17&&bias17',',rawB=first17&&bias17');
     edit('       const deltaG=', '       const deltaB=first17?tau19*rawB+(1-tau19)*anchorBias[pair19]/32:0; const rawG=');
     edit('       state=gate.push', '       const deltaG=first17?tau19*rawG+(1-tau19)*anchorGain[pair19]/32:0; state=gate.push');
  }
  if(parts.includes('soma')){
     edit('function makePure11({','function makePure11({soma,');
     edit('state=gate.push(j,t,cached[j],cs,first17', 'const offset19=first17?soma[j]:0; state=gate.push(j,t,cached[j],cs,first17');
     edit('cs,deltaB,deltaG)<0?', 'cs,deltaB+offset19,deltaG)<0?');
     edit('w/4095,deltaB,deltaG);','w/4095,deltaB+offset19,deltaG);');
  }
  if(parts.includes('noPair')||parts.includes('noSimilarity'))edit('+ pair*cs + deltaB;', '+ deltaB;');
  if(parts.includes('noSimilarity')||parts.includes('noCos'))edit('const p=.75*score+.25*u;', 'const p=.75*score+.25*.5;');
  // Rank z measures the size of the sender's learned receptive field. For a
  // broad field a single feature may poorly represent the rest of the target.
  for(const [name,formula] of Object.entries({broad:'u+z*Math.max(0,score-u)',temper:'u+z*(.5-u)',
       conflict:'u+z*Math.max(0,.5-u)',cohere:'u+z*(score-u)',reliable:'u+z*(1-unc)*Math.max(0,score-u)'})){
     if(parts.includes(name))edit('const p=.75*score+.25*u;', 'const p=.75*score+.25*('+formula+');');
  }
  if(parts.includes('noInput'))edit('now[j]+=sh*(1+Math.max(-1,Math.min(1,ce)))*.5;', 'now[j]+=sh;');
  if(parts.includes('hardStop')){
     edit('function makeTime12(weights, n, memory14, mode=', 'function makeTime12(weights, n, memory14, getThreshold, mode=');
     edit('makeTime12(weights,n,memory14,mode===', 'makeTime12(weights,n,memory14,()=>threshold,mode===');
     edit('const base = bias + prior*', 'if(cs<getThreshold())return -1; const base = bias + prior*')
  }
  if(overlap){
     const mult=parts.includes('bypass')?'syn(i,j)':parts.includes('agreement')?'Math.sqrt(syn(i,j)*syn(j,i))':'0';
     edit('function compile(i){','function transmit18(i,j,k,w){const c=arch.overlap[k]/4095;return Math.round(w*(c+(1-c)*('+mult+')))} function compile(i){')
     edit('local[row[i]+k]=(j<<12)|w','local[row[i]+k]=(j<<12)|transmit18(i,j,i*12+k,w)');
     edit('local[k]=(j<<12)|w;',`
      let h=0;while(h<12&&adj[12*j+h]!==i)h++;
      if(h===12)throw Error("reverse edge");
      local[k]=(j<<12)|transmit18(i,j,j*12+h,w);`);
  }
  if(parts.includes("pulse"))require("./pulse20.cjs").install(edit,parts);
  if(diagnose)require('../../gsn-v18/code/probe18.cjs').instrument(edit)
  const mod={exports:{}};new Function('module','arch',s)(mod,{...arch,parts,overlap,model,pulse:require("./pulse20.cjs")});return mod.exports;
}
module.exports={patch}
