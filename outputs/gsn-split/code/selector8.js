 splitPrompt(s) {
  const d=this.d,b=d.tokens,n=this.n,f=d.dictionary,S=32*d.features[s],st=d.stats,p=this.params.selector;
  check(p?.length===321,'缺少选择器参数');
  let err=0;const squares=[];
  for(let k=0;k<32;k++){err+=(f[S+k]-st[k])**2;squares.push(F(f[S+k]**2))}
  const norm=squares.slice(0,8).map((x,i)=>F(F(F(x+squares[i+8])+squares[i+16])+squares[i+24]));
  const normSq=F(F(F(norm[0]+norm[1])+F(norm[2]+norm[3]))+F(F(norm[4]+norm[5])+F(norm[6]+norm[7])));
  const ids=[s],prior=[1];
  for(let k=d.localRow[s];k<d.localRow[s+1];k++){
   const i=d.localTo[k],j=d.features[i]*32;let sim=0;
   for(let u=0;u<32;u++)sim+=f[S+u]*f[j+u];
   if(sim>0){ids.push(i);prior.push(d.localWeight[k]/4095*F(sim))}
  }
  const hidden=new Float32Array(16);
  let mx=0;
  const prompt=this.v.map((v,q)=>{
   const code=v.dict+v.stride*word(b,v.node+2*s),winner=word(b,code),vis=b[v.c+s]/255;
   const surf=F(d.surface[q*n+s]/255),w=F(F(F(vis)*b[v.quality+winner])/255);
   let label=winner,score=-Infinity,a=0;
   if(vis>0){
    const cand=new Map(),tiers=new Map();let total=0;
    for(let k=0;k<ids.length;k++){
     const i=ids[k],key=word(b,v.dict+v.stride*word(b,v.node+2*i));
     const vote=b[v.c+i]/255*prior[k];total+=vote;
     if(vote>0&&key)cand.set(key,(cand.get(key)||0)+vote);
    }
    for(let k=0;k<v.stride-2;k++){
     let mask=b[code+2+k];while(mask){const power=31-Math.clz32(mask);
      const key=8*k+8-power;
      if(!cand.has(key))cand.set(key,0);mask^=1<<power;
     }
    }
    const valid=[...cand.keys()].filter(key=>d.mass[v.offset+key]>0&&b[v.quality+key]).sort((a,b)=>a-b);
    for(const key of valid){
     const tier=Math.floor(Math.log2(d.mass[v.offset+key])),best=tiers.get(tier);
     if(!best||b[v.quality+key]>b[v.quality+best])tiers.set(tier,key);
    }
    const bins=new Set(tiers.values());
    for(const key of valid){
     const support=cand.get(key);if(!support&&!bins.has(key))continue;
     const col=v.offset+key,mass=d.mass[col],inside=member(b,code,key),ex=inside*vis;
     const quality=b[v.quality+key]/255;
     let sq=0,cos=0,dist=0;
     for(let k=0;k<32;k++){
      const mean=(d.sums[32*col+k]-ex*f[S+k])/Math.max(1,1+mass-ex);
      sq+=mean*mean;cos+=mean*f[S+k];dist+=(mean-f[S+k])**2;
     }
     const xx=[inside,+(winner===key),vis,quality,surf,support/total,Math.log1p(total),Math.log1p(mass),
      Math.log((1+mass)/(1+d.mass[v.offset+winner])),Math.sqrt(sq),cos,dist,Math.log(Math.max(1e-6,1-sq)),err/st[32],Math.log1p(support),normSq];
     hidden.fill(0);
     for(let j=0;j<16;j++){
      const x=F(F(F(xx[j])-p[j])/p[16+j]);
      for(let k=0;k<16;k++)hidden[k]+=x*p[48+16*j+k];
     }
     let h=0;
     for(let k=0;k<16;k++)h+=Math.max(0,F(hidden[k]+p[32+k]))*p[304+k];
     const logit=F(F(h)+p[320]);
     if(logit>score){score=logit;label=key;a=F(vis*quality/(1+Math.exp(-score)))}
    }
   }
   mx=Math.max(mx,a);
   return {code,winner,conf:F(vis),w,surf,label,a};
  });
  return {prompt,mx,S}
 }
