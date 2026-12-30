'use strict';
// Current coordinates: direct, recurrent within one address, recurrent across
// addresses. Each has a present and a leaky-history tap. Weights are tied by
// source class. Voltage is computed once after a synchronous frontier.
function install(edit,parts){
  if(!parts.includes("sync"))throw Error("Need the synchronous scheduler");
  edit("const gate=makeTime12(weights,n,memory14,mode==='fixed'?'learned':mode);",
       "const gate=arch.pulse.build({weights,n,memory14,codes,evidence,K,parts:arch.parts,model:arch.model});");
  edit("=context(seed);gate.begin();","=context(seed);gate.begin(seed,z,unc);");
  edit("first17&&gate.required(cached[j],cs,deltaB+offset19,deltaG)<0?0:dot(id,j),w/4095,deltaB+offset19,deltaG);",
       "dot(id,j),w/4095,deltaB+offset19,deltaG,id);");
  edit('if(gate.flush(j)){coreEpoch14[j]=epoch;done[j]=epoch;queue[b++]=j}',
       'const state20=gate.flush(j);if(state20<0){done[j]=epoch;blocked++}else if(state20){coreEpoch14[j]=epoch;done[j]=epoch;queue[b++]=j}');
}
function build({weights,n,memory14,codes,evidence,K,parts,model}){
  const [bias,prior,pair,gain,decay]=weights.w||weights;
  const fp=()=>new Float64Array(n);
  const present=[fp(),fp(),fp()],past=[fp(),fp(),fp()];
  const intercept=fp(),strength=fp(),stamp=new Uint32Array(n),last=new Uint32Array(n);
  const recording=parts.includes('record');
  const trial=recording?model: null;
  const b=recording||parts.includes('muteB')?new Array(10).fill(0):model[parts.find(k=>k.startsWith('wb'))].b;
  const w=recording||parts.includes('muteW')?new Array(12).fill(0):model[parts.find(k=>k.startsWith('wb'))].w;
  const soma=recording||parts.includes('muteB')?new Float64Array(K):model[parts.find(k=>k.startsWith('wb'))].soma;
  if(b.length!==10||w.length!==12||soma.length!==K) throw Error('pulse coefficient shape');
  const useRank=!recording&&!!model[parts.find(k=>k.startsWith('wb'))].byRank;
  let sensitivity;
  const wi=new Float64Array(6),buf=recording?new Float64Array(5*n):null;
  let seed,z,noise,high,scale,lag,mask,sid;
  let epoch=0,same,cross,stop,events,touched,recycled,maxGap,ns;
  function begin(q,rank,unc){
    epoch++;seed=q;sid=codes[q];z=2*rank-1;noise=unc;
    scale=recording?trial.stimulus[0]:1;
    lag=recording?trial.stimulus[1]:1;
    mask=recording?trial.stimulus[2]:7;
    same=cross=stop=events=touched=recycled=maxGap=ns=0;
    high=-Infinity;sensitivity=useRank?rank:1;
    for(let k=0;k<6;k++){
       wi[k]=sensitivity*(w[k]+z*w[k+6]); high=Math.max(high,wi[k])
    }
  }
  function first(j){return stamp[j]!==epoch}
  function push(j,t,p,cs,ce,sh,deltaB,deltaG,from){
    events++;
    const addr=codes[j];
    if(stamp[j]!==epoch){
      stamp[j]=epoch;touched++;last[j]=t;
      const a0=bias+prior*(2*p-1)+pair*cs+deltaB;
      const g0=Math.max(0,gain+deltaG),u=evidence[sid*K+addr]/255,v=evidence[addr*K+sid]/255;
      intercept[j]=a0+sensitivity*(b[0]+b[1]*z+b[2]*noise+b[3]*cs+b[4]*(2*u-1)+b[5]*(2*v-1)
                     +b[6]*deltaB+b[7]*(2*p-1)+b[8]*cs*z+b[9]*z*(2*p-1))+soma[addr];
      strength[j]=g0;
      if(recording){const i=5*j;buf[i]=cs;buf[i+1]=u;buf[i+2]=v;buf[i+3]=deltaB;buf[i+4]=p}
      // Any later weighted pulse sum is inside the convex hull of {0,G_k}.
      if(!recording&&intercept[j]<0&&intercept[j]+Math.max(0,g0+high)<=0){stop++;return -1}
      for(let k=0;k<3;k++)present[k][j]=past[k][j]=0;
    }else if(last[j]!==t){
      const gap=t-last[j];
      recycled++;if(gap>maxGap)maxGap=gap;
      const keep=parts.includes('sameOnly')?0:memory14[j]**(gap*lag);
      for(let k=0;k<3;k++){
        past[k][j]=keep*(past[k][j]+present[k][j]);
        present[k][j]=0;
      }
      last[j]=t;
    }
    const ch=from===seed?0:codes[from]===addr?1:2;
    if((mask>>ch)&1)present[ch][j]+=scale*sh*(1+ce)*.5;
    return 0;
  }
  function flush(j){
    const a=intercept[j],g=strength[j];
    let U=a,Q=0,I=0,H=0;
    // Sign of (1+sum M)*voltage. No division or history scan per spike.
    for(let k=0;k<3;k++){
       const im=present[k][j],hold=past[k][j];
       U+=(a+g+wi[k])*im;Q+=(a+g+wi[k+3])*hold;I+=im;H+=hold;
    }
    const state=a<0&&a+Math.max(0,g+high)<=0?-1:
                (I+H>0&&U+Q>=0?(I>0&&U>=0?1:2):0);
    if(state===1)same++;else if(state===2)cross++;else if(state<0)stop++;
    if(recording){
      // Uniform reservoir over all receiver decisions within this replay.
      let slot=ns++;
      if(slot>=trial.limit)slot=trial.rng(ns);
      if(slot<trial.limit){
        const ix=5*j,r=trial.log;let at=slot*22;
        r[at++]=seed;r[at++]=j;r[at++]=last[j];r[at++]=state;
        r[at++]=a;r[at++]=g;r[at++]=z;r[at++]=noise;
        for(let h=0;h<5;h++)r[at++]=buf[ix+h];
        for(let h=0;h<3;h++)r[at++]=present[h][j];
        for(let h=0;h<3;h++)r[at++]=past[h][j];
        r[at++]=memory14[j];r[at++]=trial.cycle;r[at++]=trial.pattern;
      }
      trial.n=ns;
    }
    return state;
  }
  return {begin,first,push,flush,decay,stats(){
    return {same,cross,stop,events,touched,recycled,maxGap,decay,wait:touched-same-cross-stop}
  }};
}
module.exports={install,build};
