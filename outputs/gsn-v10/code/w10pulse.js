// A seed selects candidate prototypes from the active teacher only.
class Pulses{
 constructor(n,d,v,model,gain,accelerator=null){
  this.n=n;this.d=d;this.v=v;this.model=model;this.gain=gain;
  this.epoch=0;this.x=new Float32Array(24);this.hidden=new Float32Array(16);
  this.accelerator=accelerator;
  if(!this.accelerator)for(const k of ['done','stamp','t0','t1','w0','w1','queue'])this[k]=new Int32Array(n);
 }
 anchor(s){
  const d=this.d,b=d.tokens,f=d.dictionary,S=32*s,st=d.stats;
  let err=0;for(let k=0;k<32;k++)err+=(f[S+k]-st[k])**2;
  const ids=[s],prior=[1];
  for(let k=12*s;k<12*s+12;k++){
   const i=d.local[k]>>>12,j=i*32;let sim=0;
   for(let u=0;u<32;u++)sim+=f[S+u]*f[j+u];
   if(sim>0){ids.push(i);prior.push((d.local[k]&4095)/4095*F(sim))}
  }
  const prompt=this.v.map((v,q)=>{
   const code=v.dict+v.stride*word(b,v.node+2*s),winner=word(b,code),vis=b[v.c+s]/255;
   const surf=F(d.surface[q*this.n+s]/255),w=F(F(F(vis)*b[v.quality+winner])/255);
   let label=winner,score=-Infinity,a=0,chosen=-Infinity;
   if(vis>0){
    const cand=new Map();
    for(let k=0;k<ids.length;k++){
     const i=ids[k],key=word(b,v.dict+v.stride*word(b,v.node+2*i)),vote=b[v.c+i]/255*prior[k];
     if(vote>0&&key)cand.set(key,(cand.get(key)||0)+vote)
    }
    for(const key of [...cand.keys()].sort((a,b)=>a-b)){
     const support=cand.get(key),col=v.offset+key,mass=d.mass[col],ex=member(b,code,key)*vis;
     if(mass<=ex||!b[v.quality+key])continue;
     const quality=b[v.quality+key]/255;
     let sq=0,dist=0;
     for(let k=0;k<32;k++){
      const mean=(d.sums[32*col+k]-ex*f[S+k])/Math.max(1,1+mass-ex);
      sq+=mean*mean;dist+=(mean-f[S+k])**2
     }
     const varLog=F(Math.log(Math.max(1e-6,1-sq)));
     const ll=-.5*Math.sqrt(2*st[33])*(varLog+F(dist)*Math.exp(-varLog))-Math.LN2;
     const joint=ll+Math.log(quality*Math.expm1(F(Math.log1p(support))));
     if(joint>score){score=joint;label=key;chosen=ll;a=vis*quality}
    }
   }
   return {code,winner,conf:F(vis),w,surf,label,a,chosen}
  });
  const top=Math.max(...prompt.map(v=>v.chosen)),nullScore=-.5*Math.sqrt(2*st[33])*(Math.log(st[32])+err/st[32])+Math.log(.5);
  let peak=top;
  if(d.calibration==='CA'&&Number.isFinite(top)){
   // Compare the winning camera's estimated support to the other visible projections.
   // Its excess evidence can shrink only when the remaining cameras agree.
   const area=prompt.map((h,i)=>d.mass[this.v[i].offset+h.label]);
   let arg=0,second=-Infinity,power=0,bestSupport=0,peakSupport=0;
   for(let i=0;i<15;i++)if(prompt[i].chosen>prompt[arg].chosen)arg=i;
   for(let i=0;i<15;i++){
    let support=0;
    for(let j=0;j<15;j++)if(i!==j)support+=Math.min(area[i],area[j])/Math.max(1.e-12,area[i],area[j])*prompt[j].a;
    bestSupport=Math.max(bestSupport,support);
    if(i===arg)peakSupport=support;
    else second=Math.max(second,prompt[i].chosen);
    power+=prompt[i].a*Math.exp(prompt[i].chosen-top)
   }
   const trust=peakSupport/Math.max(1.e-12,bestSupport),single=prompt[arg].a;
   const balance=Math.sqrt(Math.min(1,Math.max(0,power-single)/Math.max(1.e-12,single)));
   if(Number.isFinite(second))peak=top-(1-trust)*(top-second)*balance
  }
  const norm=Math.max(peak,nullScore)+Math.log1p(Math.exp(-Math.abs(peak-nullScore)));
  let mx=0;for(const v of prompt){v.a=F(v.a*Math.exp(Math.min(0,v.chosen-norm)));mx=Math.max(mx,v.a)}
  return {prompt,mx,S}
 }
 accept(j,z,model){
  const d=this.d,b=d.tokens,x=this.x,f=d.dictionary,S=z.S,J=32*j;let cosine=0;
  for(let k=0;k<32;k++)cosine=F(cosine+F(f[S+k]*f[J+k]));
  let vis=0,w=0,y=0,n=0,a=0,t=0,r=0,ry=0,m=0,my=0,u=0,uy=0,ss=0,s=0,sy=0,sr=0,sry=0,sa=0,say=0,p=0,peak=0,peakY=0,sep=0,unobserved=1,physical=1,zero=1,one=0;
  for(let i=0;i<15;i++){
   const v=this.v[i],h=z.prompt[i],c=F(b[v.c+j]/255),vj=F(d.surface[i*this.n+j]/255);
   vis=F(vis+c);p=F(p+vj);
   if(!c||!h.conf)continue;
   const addr=v.dict+v.stride*word(b,v.node+2*j),k=word(b,addr);
   const on=member(b,addr,h.winner),ok=member(b,addr,h.label),back=member(b,h.code,k);
   const l=Math.min(c,h.conf),wt=F(F(l*b[v.quality+h.winner])/255),rw=F(F(l*b[v.quality+k])/255);
   const aw=F(ratio(h.a,z.mx)*c),surf=Math.min(h.surf,vj);
   {const vote=F(h.w*c);one=F(F(one*F(1-vote))+F(zero*vote));zero=F(zero*F(1-vote))}
   physical=F(physical*F(1-F(h.conf*c)));
   unobserved=F(unobserved*F(1-F(h.a*c)));
   w=F(w+wt);y=F(y+wt*on);n=F(n+h.w);a=F(a+aw);t=F(t+aw*ok);r=F(r+rw);ry=F(ry+rw*back);
   const mr=F(wt*rw),wa=F(wt*aw),ws=F(wt*surf),rs=F(rw*surf),as=F(aw*surf);
   m=F(m+mr);my=F(my+mr*on*back);sep=F(sep+mr*(1-on)*(1-back));
   u=F(u+wa);uy=F(uy+wa*on*ok);ss=F(ss+surf);s=F(s+ws);sy=F(sy+ws*on);
   sr=F(sr+rs);sry=F(sry+rs*back);sa=F(sa+as);say=F(say+as*ok);
   if(as>peak){peak=as;peakY=ok}
  }
  const q=F(1-unobserved);if(F(1-physical)<.5)return false;
  x[0]=cosine;x[1]=cosine*cosine;x[2]=ratio(y,w);x[3]=w/15;x[4]=ratio(w,vis);x[5]=vis/15;
  x[6]=w>0;x[7]=ratio(w,n);x[8]=ratio(t,a);x[9]=ratio(ry,r);x[10]=ratio(my,m);x[11]=ratio(sep,m);x[12]=ratio(uy,u);
  x[13]=a/15;x[14]=r/15;x[15]=a>0;x[16]=ratio(sy,s);x[17]=p/15;x[18]=ss/15;x[19]=s/15;
  x[20]=ratio(say,sa);x[21]=ratio(sry,sr);x[22]=peakY;x[23]=sa/15;
  const prob=this.prob(x,model);
  if(F(q*prob)>=.5)return true;
  if(F(F(1-physical)*prob)<.5)return false;
  x[1]=q;x[6]=F(1-physical);
  let gain=this.prob(x,this.gain);
  gain=F(gain*Math.max(0,F(F(1-zero)-one)));
  return F(prob*F(q+F(gain*F(x[6]-q))))>=.5;
 }
 prob(x,model){
  const h=this.hidden;
  for(let k=0;k<16;k++)h[k]=model[k];
  for(let i=0;i<24;i++)for(let k=0;k<16;k++)h[k]+=x[i]*model[16+16*i+k];
  let score=model[416];for(let k=0;k<16;k++)score=F(score+Math.max(0,h[k])*model[400+k]);
  return F(1/F(1+F(Math.exp(-score))));
 }
 predict(seed){
  if(seed<0)return {ids:new Int32Array(),waves:[],blocked:0};
  const {n,d,stamp,done,t0,t1,w0,w1,queue}=this;
  check(seed<n);const tStart=performance.now(),epoch=++this.epoch,z=this.anchor(seed);
  const fast=this.accelerator;if(fast)fast.setPrompt(z);
  const tAnchor=performance.now();
  if(fast)return fast.run(seed,z,epoch,tStart,tAnchor);
  let a=0,b=1,t=0,blocked=0;done[seed]=epoch;queue[0]=seed;const waves=[1];
  while(a<b&&b<n){
   const end=b;t++;
   for(;a<end&&b<n;a++){
    const i=queue[a];
    for(let k=d.row[i];k<d.row[i+1]&&b<n;k++){
     const j=d.relay[k]>>>12,w=d.relay[k]&4095,m=1;
     if(done[j]===epoch)continue;
     if(w!==4095){
      if(stamp[j]!==epoch){stamp[j]=epoch;t0[j]=t;t1[j]=0;w0[j]=w;w1[j]=0;continue}
      if(t-t0[j]>m||(w+w0[j]<4095&&(t-t1[j]>m||w+w0[j]+w1[j]<4095))){
       t1[j]=t0[j];w1[j]=w0[j];w0[j]=w;t0[j]=t;continue
      }
     }
     done[j]=epoch;
     if(this.accept(j,z,this.model))queue[b++]=j;else blocked++
    }
   }
   if(b>end)waves.push(b)
  }
  const elapsed=performance.now()-tAnchor;
  return {ids:queue.slice(0,b),waves,blocked,anchorMs:tAnchor-tStart,propagateMs:elapsed}
 }
}
// SH moments of the seed's outgoing weighted impulses, with the 3DGS real basis.
function synapse(net,xyz,seed,out){
 const directions=[],weights=[],active=[],target=[],sh=new Array(16).fill(0),d=net.d;
 const first=new Set(out.ids.subarray(1,out.waves[1]||1));
 for(let k=d.row[seed];k<d.row[seed+1];k++){
  const j=d.relay[k]>>>12,w=(d.relay[k]&4095)/4095;
  let x=xyz[3*j]-xyz[3*seed],y=xyz[3*j+1]-xyz[3*seed+1],z=xyz[3*j+2]-xyz[3*seed+2];
  const len=Math.hypot(x,y,z);if(!len)continue;
  x/=len;y/=len;z/=len;directions.push(x,y,z);weights.push(w);active.push(+first.has(j));target.push(j);
  const xx=x*x,yy=y*y,zz=z*z,xy=x*y;
  const v=[.2820947918,-.4886025119*y,.4886025119*z,-.4886025119*x,
   1.0925484306*xy,-1.0925484306*y*z,.3153915653*(2*zz-xx-yy),-1.0925484306*x*z,.5462742153*(xx-yy),
   -.5900435899*y*(3*xx-yy),2.8906114426*xy*z,-.4570457995*y*(4*zz-xx-yy),.3731763326*z*(2*zz-3*(xx+yy)),
   -.4570457995*x*(4*zz-xx-yy),1.4453057213*z*(xx-yy),-.5900435899*x*(xx-3*yy)];
  for(let k=0;k<16;k++)sh[k]+=w*v[k]
 }
 return {directions,weights,sh,active,target}
}
