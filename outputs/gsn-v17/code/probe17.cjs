'use strict';
// Instrument only after the independent blind ledger is saved. Status 8 is a
// counterfactual on an uncontacted neuron. It is never counted as a rejected input.
function instrument(edit) {
  edit('const memory14=new Float32Array(n);','const trace=new Uint8Array(n),prob17=new Uint16Array(n);const memory14=new Float32Array(n);');
  edit('coreEpoch14[seed]=epoch;', 'trace[seed]=6;coreEpoch14[seed]=epoch;');
  edit('if(!valid[j]){invalid++;','if(!valid[j]){trace[j]=7;invalid++;');
  edit('if(state<0){done[j]=epoch;','if(state<0){trace[j]=1;done[j]=epoch;');
  edit('if(!state)continue;', 'if(!state){trace[j]=2;continue} trace[j]=state===1?3:4;');
  edit('if(done[j]===epoch)stopped14++;else wait14++;','trace[j]=5;if(done[j]===epoch)stopped14++;else wait14++;');
  edit('return {n,d:{row,relay:local','return {trace,prob17,n,d:{row,relay:local');
  const end='return {ids:queue.slice(0,b),waves,blocked,events,learned:true';
  edit(end,`
  for(let j=0;j<n;j++){
      if(!valid[j]){if(!trace[j])trace[j]=7;continue}
      const base=post[codes[j]],v=dot(seed,j);
      const u=1/(1+Math.exp((threshold-v)*4/Math.max(.05,1-threshold)));
      const score=base*base/(base*base+(1-base)*(1-base));
      const p=.75*score+.25*u;
      const belief=Math.fround(pLift(p,(1-2*cut)*(1-2*z)*Math.min(1,2*base)));
      const index=codes[seed]*K+codes[j];
      const required=gate.required(belief,v,bias17?bias17[index]/32:0,release17?release17[index]/32:0);
      if(trace[j]===0&&required<0)trace[j]=8;
      if(trace[j]===1 && !(required<0))throw Error('false stop');
      if(trace[j]>=2&&trace[j]<=4 && required<0)throw Error('invalid spike');
      prob17[j]=Math.round(4095*belief);
  }
  `+end)
}
module.exports={instrument}
if(require.main===module){
  const fs=require('node:fs'),root=process.argv[2],{field,sha}=require('./field17.cjs'),f=field(root);
  for(const [tag,method]of Object.entries(f.m.methods)){
    const {net,predict,validate}=f.make(method);
    const fd=fs.openSync(root+'/'+tag+'.states','w'),checks=[];
    const fd2=tag==='U16'?fs.openSync(root+'/'+tag+'.scores','w'):null;
    for(const q of f.m.rows){
      net.trace.fill(0);net.prob17.fill(0);
      const out=predict(q.seed);
      checks.push(sha(out.ids));fs.writeFileSync(fd,net.trace);
      if(fd2!==null)fs.writeFileSync(fd2,net.prob17);
    }
    validate();fs.closeSync(fd);if(fd2!==null)fs.closeSync(fd2);
    fs.writeFileSync(root+'/'+tag+'.checks',JSON.stringify(checks));
  }
}
