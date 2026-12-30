'use strict';
const {build:feedback}=require('./feedback14.cjs');
function build(mode,src,emit=false){
 const [how,time='vary',q='reciprocal',lift='odds',sh='cubic']=mode.split('_');
 let s=feedback(q+'-'+lift+'-'+sh,src,true);
 if(time!=='flat'){
   s=s.replace('function makeTime12(weights, n, mode=', 'function makeTime12(weights, n, memory14, mode=')
    .replace('const gate=makeTime12(weights,n,mode=',`const memory14=new Float32Array(n);
 const gate=makeTime12(weights,n,memory14,mode=`)
    .replace('      old[j]=(old[j]+now[j])*(gap===1?rho:rho**gap);',`      const keep=mode==='learned'?memory14[j]:rho;
      old[j]=(old[j]+now[j])*(gap===1?keep:keep**gap);`)
    .replace('       stamp[j]=epoch;',`       if(!memory14[j]){
         // Per-receiver Beta posterior from this neuron's own directed contacts.
         let agree=1,obs=2;
         const c=K*codes[j];
         for(let r=0;r<12;r++){
           const e=codes[adj[12*j+r]];if(!e)continue;
           agree+=Math.sqrt(W[c+e]*W[e*K+codes[j]])/255;obs++
         }
         const h=agree/obs,rho=gate.decay;
         memory14[j]=rho*h/(rho*h+(1-rho)*(1-h))
       }
       stamp[j]=epoch;`);
   if(!s.includes('const keep=mode'))throw Error('memory')
 }
 if(how!=='none'){
  s=s.replace('function makePure11({','function makePure11({read14,');
  const evidence={
    direct:'read14[0]+read14[1]*(2*anchor-1)+read14[2]*logit+read14[3]*cs',
    paired:'read14[0]+read14[1]*(anchor+cached[j]-1)+read14[2]*logit+read14[3]*cs',
    equal:'read14[0]+read14[1]*(2*source-1)+read14[2]*logit+read14[3]*cs',
    reliable:'read14[0]+read14[1]*(2*anchor-1)+read14[2]*logit+read14[3]*cs+Math.log(r)',
    dual:'read14[0]+read14[1]*(2*anchor-1)+read14[2]*logit+read14[3]*cs+Math.log(r/(1-r))',
    intrinsic:'read14[0]+read14[1]*(2*anchor-1)+read14[2]*logit+read14[3]*cs+Math.log(r)*2',
    retry:'b0+prior*(2*anchor-1)+pair*cs+gain*r+logit',
    sphere:'read14[0]+read14[1]*(2*cached[j]-1)+read14[2]*logit+read14[3]*cs',
    signal:'read14[0]+read14[1]*(2*cached[j]-1)+read14[2]*logit+read14[3]*cs',
    body:'read14[0]+read14[2]*logit+read14[3]*cs',
    joint:'read14[0]+read14[1]*(r+cached[j]-1)+read14[2]*logit+read14[3]*cs',
    blind:'read14[0]+read14[1]*(2*post[codes[j]]-1)+read14[2]*logit+read14[3]*cs',
    masked:'read14[0]+read14[1]*(2*r-1)+read14[2]*logit+read14[3]*cs',
    beta:'b0+prior*(2*cached[j]-1)+pair*cs+gain*r+logit',
    mean:'b0+prior*(2*cached[j]-1)+pair*cs+gain*r',
    post:'b0+prior*(2*cached[j]-1)+pair*cs+gain*r+2*logit',
    local:'b0+prior*(2*r-1)+pair*cs',
    mix:'b0+prior*(r+cached[j]-1)+pair*cs+gain*r',
    spatial:'b0+prior*(2*r-1)+pair*cs+gain*cached[j]',
    smooth:'b0+prior*(2*r-1)+pair*cs+gain*cached[j]+logit',
    rate:'b0+prior*(2*r-1)+pair*cs+gain*r',
    bayes:'b0+prior*(2*cached[j]-1)+pair*cs+gain+logit',
    spike:'b0+prior*(2*cached[j]-1)+pair*cs+gain+2*logit'
  }[how];if(!evidence)throw Error(how);
  s=s.replace(' const done=new Uint32Array(n),',' const readout14=new Int32Array(n);let num14=0;\n const done=new Uint32Array(n),')
    .replace('   if(b>end)waves.push(b)','   if(b>end)waves.push(b)')
    .replace('query(seed);const {z','num14=0;query(seed);const {z')
    .replace('       stamp[j]=epoch;','       readout14[num14++]=j; stamp[j]=epoch;')
    .replace('  const events=gate.stats();events.invalid=invalid;',`  const events=gate.stats();events.invalid=invalid;
  // Quiescent soma readout. Only senders on the causal frontier are visible,
  // all readouts share one time step and no readout becomes an axon.
  const core=b,[b0,prior,pair,gain]=weights;
  let stopped14=0,wait14=0;
  for(let i=0;i<num14;i++){
    const j=readout14[i];
    if(done[j]===epoch&&mem[j]===epoch)continue;
    let mass=1,total=2;
    for(let k=0;k<12;k++){
     const v=adj[12*j+k];if(!valid[v])continue;
     const w=(1+dot(v,j))*.5;
     if(mem[v]===epoch)mass+=w;
     total+=w
    }
    const r=mass/total,logit=Math.log(mass/(total-mass)),cs=dot(seed,j);
    const source=W[codes[seed]*K+codes[j]]/255;
    const angular=1/(1+Math.exp((threshold-cs)*4/Math.max(.05,1-threshold)));
    const anchor=.75*(source*source/(source*source+(1-source)*(1-source)))+.25*angular;
    if(${evidence}>=0){
      if(done[j]===epoch)stopped14++;else wait14++;
      queue[b++]=j
    }
  }
  if(b>core)waves.push(b);
  events.terminal=b-core;events.terminalStop=stopped14;events.terminalWait=wait14;
  events.stop-=stopped14;events.wait-=wait14;blocked-=stopped14;`)
    .replace('  done[seed]=epoch;', '  mem[seed]=epoch;done[seed]=epoch;')
    .replace('     done[j]=epoch;queue[b++]=j','     mem[j]=epoch;done[j]=epoch;queue[b++]=j');
  if(!s.includes('mem[seed]=epoch')||!s.includes('num14=0;query')||!s.includes('mem[j]=epoch;done'))throw Error('missing');
 }
 return emit?s:new Function(s+';return makePure11;')()
}
module.exports={build};
