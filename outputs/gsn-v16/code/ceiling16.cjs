'use strict';
// Counterfactual upper bound only. Evaluate all silent nodes AFTER the real queue terminates.
const fs=require('node:fs'),assert=require('node:assert/strict');
let src=fs.readFileSync(__dirname+'/trace16.cjs','utf8');
const cut="const patched={exports:{}},viewer={exports:{}};";
const mark='return {ids:queue.slice(0,b),waves,blocked,events,learned:true';
const post=`
  for(let j=0;j<n;j++)if(trace[j]===0){
      if(!valid[j]){trace[j]=7;continue}
      const base=post[codes[j]],v=dot(seed,j);
      const u=1/(1+Math.exp((threshold-v)*4/Math.max(.05,1-threshold)));
      const score=base*base/(base*base+(1-base)*(1-base));
      const p=.75*score+.25*u;
      const belief=pLift(p,(1-2*cut)*(1-2*z)*Math.min(1,2*base));
      if(gate.required(belief,v)<0)trace[j]=8;
  }
`;
assert.equal(src.split(cut).length,2);
src=src.replace(cut,'edit(mark,post+mark);'+cut);
new Function('require','__dirname','post','mark',src)(require,__dirname,post,mark)
