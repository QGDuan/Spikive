'use strict';
function task({n,codes,W,K}){
 const masses=new Float64Array(K),sums=new Float64Array(K),thresholds=new Float64Array(K),unc=new Float64Array(K);
 for(let i=0;i<n;i++)masses[codes[i]]++;
 masses[0]=0;
 for(let i=1;i<K;i++){
    let a=0,b=0;
    for(let j=1,k=K*i;j<K;j++){const w=W[k+j]/255;a+=w*masses[j];b+=w*w*masses[j]}
    sums[i]=b;unc[i]=a?1-b/a:0
 }
 let total=0;for(let i=1;i<K;i++)total+=masses[i];
 const ids=Array.from({length:K-1},(_,i)=>i+1).sort((a,b)=>sums[a]-sums[b]);let m=0;
 for(const id of ids){thresholds[id]=(m+.5*masses[id])/(total||1);m+=masses[id]}
 const bins=new Float64Array(256);
 return function(seed){
    const c=codes[seed],p=c*K;bins.fill(0);let area=0;
    for(let j=1;j<K;j++){const w=W[p+j];if(w){bins[w]+=masses[j];area+=masses[j]*w/255}}
    let cut=0,v=0,tp=0;
    for(let i=255;i>=1;i--){
      if(i/255<cut)break;
      tp+=bins[i]*i/255;v+=bins[i];if(v>0)cut=tp/(area+v)
    }
    const z=thresholds[c],u=unc[c];
    return {z,u,cut}
 }
}
function query14({n,codes,W,f,K,valid,adj,dot,threshold,post},mode){
 const feat=new Float64Array(K*32),count=new Float64Array(K);
 for(let i=0;i<n;i++)if(codes[i]&&valid[i]){
   const c=codes[i];count[c]++;
   for(let a=0;a<32;a++)feat[c*32+a]+=f[i*32+a]
 }
 for(let i=1;i<K;i++){
   let l=0;for(let a=0;a<32;a++)l+=feat[32*i+a]**2;
   l=1/(Math.sqrt(l)||1);for(let a=0;a<32;a++)feat[32*i+a]*=l;

 }
 const num=3;
 const winners=new Int32Array(num),scores=new Float64Array(num);
 return function(seed){
   const c=codes[seed],p=K*c;post.fill(0);
   if(!c)return;
   winners.fill(0);scores.fill(0);
   for(let i=1;i<K;i++){
      const w=W[i*K+c]/255;if(!w)continue;
      let sim=0;for(let a=0;a<32;a++)sim+=feat[32*i+a]*f[32*seed+a];
      let z=w*Math.exp((sim-1)/(1-threshold));
      z*=W[p+i]/255;

      let l=num-1;if(z<=scores[l])continue;
      while(l>0&&z>scores[l-1]){scores[l]=scores[l-1];winners[l]=winners[l-1];l--}
      winners[l]=i;scores[l]=z
   }
   const total=scores.reduce((a,b)=>a+b,0);
   for(let k=1;k<K;k++){
     const base=W[p+k]/255;let a=0;
     for(let j=0;j<num;j++)a+=scores[j]*W[winners[j]*K+k];
     a=total?a/(255*total):base;

     post[k]=a
   }
   post[c]=1
 }
}
// Per-model, per-reconstruction leaky integrate-and-fire readout.
// No previous decoder, camera, task label or old mask is required.
// Call begin per stimulus, push each live arc once until fired or stopped.
function makeTime12(weights, n, memory14, mode='learned') {
  const params = weights.w || weights;
  if (!Number.isSafeInteger(n) || n < 1 || (weights.n !== undefined && weights.n !== n)
      || !['learned','same','flat','posterior'].includes(mode)
      || params.length !== 5 || !params.every(Number.isFinite)) throw Error('time12 parameters');
  const [bias,prior,pair,gain,decay] = params;
  if (Math.min(prior,pair,gain,decay)<0 || decay>1) throw Error('nonmonotonic time12 weights');
  const rho = mode==='same' ? 0 : mode==='flat' ? 1 : decay;
  const stamp = new Uint32Array(n), last = new Uint32Array(n);
  const now = new Float64Array(n), old = new Float64Array(n), need = new Float64Array(n);
  let epoch=0, same=0, cross=0, stop=0, events=0, touched=0, recycled=0, maxGap=0;
  function begin() {
    if (++epoch===0xffffffff) { epoch=1;stamp.fill(0) }
    same=cross=stop=events=touched=recycled=maxGap=0;
  }
  function first(j) { return stamp[j]!==epoch }
  // Invert the saturating current gain*m/(1+m) once per touched receiver.
  // A finite pulse train cannot compensate a non-positive upper bound.
  function required(p,cs,j=-1) {
    if (mode==='posterior') return p>=.5 ? 0 : -1;
    const base = bias + prior*(2*p-1) + pair*cs+(j>=0?corr[j]:0);
    return base>=0 ? 0 : base+(j>=0?amplitude[j]:gain)>0 ? -base/(base+(j>=0?amplitude[j]:gain)) : -1;
  }
  // nowMass and oldCredit here are already SH-weighted, the latter decayed.
  function score(p,cs,nowMass,oldCredit) {
    const req=required(p,cs);
    if (req<0) return -1;
    if (nowMass>=req) return 1;
    return rho>0 && nowMass+oldCredit>=req ? 2 : 0;
  }
  // Returns -1 (stop), 0 (wait), 1 (current alone), 2 (history needed).
  // p, cs are consumed only on first contact. ce=cos(i,j), sh in (0,1].
  function push(j,t,p,cs,ce,sh) {
    events++;
    if (stamp[j]!==epoch) {
      stamp[j]=epoch;touched++;last[j]=t;now[j]=old[j]=0;
      need[j]=required(p,cs,j);
      if (need[j]<0) {stop++;return -1}
    } else if (last[j]!==t) {
      const gap=t-last[j];
      recycled++;if (gap>maxGap) maxGap=gap;
      const keep=mode==='learned'?memory14[j]:rho;
      old[j]=(old[j]+now[j])*(gap===1?keep:keep**gap);
      last[j]=t;now[j]=0;
    }
    now[j]+=sh*(1+Math.max(-1,Math.min(1,ce)))*.5;
    if (now[j]>=need[j]) {same++;return 1}
    const full=now[j]+old[j], a=branch[j];
    const enough=a===0?full>=need[j]:(a*now[j]/(1+now[j])+(1-a)*full/(1+full)>=need[j]/(1+need[j]));
    if (enough) {cross++;return 2}
    return 0;
  }
  function stats() {
    return {same,cross,stop,wait:touched-same-cross-stop,events,touched,recycled,maxGap,decay:rho};
  }
  return {begin,first,push,score,required,stats,decay:rho,usesCos:pair!==0};
}

function topology12(adj,n,order){
 const reverse=new Uint16Array(n),counts=new Uint32Array(n);
 for(let u=0;u<n;u++){const i=order?order[u]:u;for(let k=0;k<12;k++){
   const j=adj[12*i+k];let seen=false;
   for(let p=12*j;p<12*j+12;p++)if(adj[p]===i){seen=true;break}
   if(!seen){counts[j]++;reverse[i]|=1<<k}
 }
 }return {reverse,counts}
}
/* Frozen features and a freshly learned, model-local synaptic matrix. */
function makePure11({bridge,wide,gates,plastic,localBias,mixing,stage,read14,histogram14,n,xyz,adj,codes,W,weights,topology,disableFar=false,disableSH=false,direct=false},f,config='learned-odds'){
 const [mode,style]=config.split('-'),K=direct?0:Math.sqrt(W.length),far=!direct&&!disableFar&&style!=='near';
 if(style!=='odds')throw Error('unsupported synapse configuration');
 if(n<1||n>=1048576||xyz.length!==3*n||adj.length!==12*n||f.length!==32*n||(!direct&&(codes.length!==n||K!==2048)))throw Error('invalid network');
 const memory14=new Float32Array(n);
 const gate=makeTime12(weights,n,memory14,mode==='fixed'?'learned':mode);
 const row=new Uint32Array(n+1),queue=new Int32Array(n);

 const {reverse,counts}=topology||topology12(adj,n);
 for(let i=0;i<n;i++)row[i+1]=row[i]+counts[i]+12+(far&&codes[i]?1:0);
 const local=new Uint32Array(row[n]);let next=row.slice(0,n);
 for(let i=0;i<n;i++){
  let flags=reverse[i];
  while(flags){
   const k=31-Math.clz32(flags&-flags);flags&=flags-1;
   local[(next[adj[12*i+k]]++)+12]=2*i+(k<4?1:0)
  }
 }
 next=null;
 // One distal recurrent synapse per observed neuron, independent of query.
 if(far){
  const first=new Int32Array(K).fill(-1),last=first.slice();
  for(let i=0;i<n;i++){
   const c=codes[i];if(!c)continue;
   if(first[c]<0)first[c]=i;
   else local[row[last[c]+1]-1]=(i<<12)|4095;
   last[c]=i
  }
  for(let c=1;c<K;c++)if(last[c]>=0)local[row[last[c]+1]-1]=(first[c]<<12)|4095
 }

 const N=256,near=new Int32Array(N),nulls=new Int32Array(N);
 const dot=(a,b)=>{let v=0;for(let k=0;k<32;k++)v+=f[32*a+k]*f[32*b+k];return Math.min(1,Math.max(-1,v))};
 const valid=new Uint8Array(n),ready=new Uint8Array(n);
 for(let i=0;i<n;i++){valid[i]=+(dot(i,i)>.5)}

 let pos=0,neg=0,threshold=0,low=0,median=0;
 const bin=v=>Math.min(N-1,Math.floor((v+1)*(N/2)));
 if(histogram14){
  [threshold,low,median,pos,neg]=histogram14
 }else{
 for(let i=0;i<n;i++)if(valid[i]){
  const h=Math.imul(i,2654435761)>>>0,j=adj[12*i+h%12],k=h%n;
  if(valid[j]){near[bin(dot(i,j))]++;pos++}
  if(valid[k]&&k!==i){nulls[bin(dot(i,k))]++;neg++}
 }
 let advantage=0,best=-Infinity;
 for(let k=N/2;k<N;k++){
  advantage+=nulls[k]/(neg||1)-near[k]/(pos||1);
  if(advantage>best){best=advantage;threshold=(k+1)*2/N-1}
 }
 if(!pos||!neg||threshold>=1)threshold=.85;
 let miss=0,fp=1,risk=Infinity;
 for(let k=0;k<N;k++){
  miss+=near[k]/(pos||1);fp-=nulls[k]/(neg||1);
  const v=(k+1)*2/N-1;
  if(fp>=.5)median=v;
  if(v>=0&&v<=threshold&&2*miss+fp<risk){risk=2*miss+fp;low=v}
 }

 }
 const syn=(a,b)=>direct?0:W[codes[a]*K+codes[b]]/255;
 const edge=(a,b)=>Math.max(syn(a,b),.5*(1+dot(a,b)));
 const post=new Float32Array(K);
 const fixed=mode==='fixed',rank=style==='direct';
 const query=direct?()=>{}:query14({n,codes,W,f,K,valid,adj,dot,threshold,post},"reciprocal");
 const xx=new Float64Array(12),yy=new Float64Array(12),zz=new Float64Array(12),sim=new Float64Array(12);
 // The positive zonal kernel (1 + cos(angle))^3 spans real SH 0..3 on the
 // direction field. The graph stores each active outgoing edge only once.
 function compile(i){
  ready[i]=1;

  for(let k=0;k<12;k++){
   const j=adj[12*i+k],a=xyz[3*j]-xyz[3*i],b=xyz[3*j+1]-xyz[3*i+1],c=xyz[3*j+2]-xyz[3*i+2];
   const r=1/Math.sqrt(a*a+b*b+c*c||1),x=xx[k]=a*r,y=yy[k]=b*r,z=zz[k]=c*r;
   sim[k]=edge(i,j);

  }
  function sh3(x,y,z){
   let num=0,den=0;
   for(let l=0;l<12;l++){
    const v=1+x*xx[l]+y*yy[l]+z*zz[l],w=v*v*v;
    num+=w*sim[l];den+=w
   }
   return den>0?num/den:0
  }
  for(let k=0;k<12;k++){
   const j=adj[12*i+k],x=xx[k],y=yy[k],z=zz[k];
   const q=Math.min(1,Math.max(0,sh3(x,y,z)));
   const w=sim[k]<.5?0:(disableSH||k<4)?4095:Math.floor(4095*q);
   local[row[i]+k]=(j<<12)|w
  }
  // Reverse arcs query the current source's directional field. A strong
  // incoming rank is inherited only on an added reverse arc.
  for(let k=row[i]+12;k<row[i+1]-(far&&codes[i]?1:0);k++){
   const encoded=local[k],j=encoded>>>1;
   const a=xyz[3*j]-xyz[3*i],b=xyz[3*j+1]-xyz[3*i+1],c=xyz[3*j+2]-xyz[3*i+2];
   const r=1/Math.sqrt(a*a+b*b+c*c||1),x=a*r,y=b*r,z=c*r;
   const q=Math.min(1,Math.max(0,sh3(x,y,z)));
   const s=edge(i,j);
   const w=s<.5?0:(disableSH||(encoded&1))?4095:Math.floor(4095*q);
   local[k]=(j<<12)|w;
  }
 }

 const coreEpoch14=new Uint32Array(n),readout14=new Int32Array(n);let num14=0;
 const done=new Uint32Array(n),mem=new Uint32Array(n),stamp=new Uint32Array(n),cached=new Float32Array(n);
 const old=fixed?new Float32Array(n):null,mass=fixed?new Float32Array(n):null;
 let epoch=0;
 const context=direct?()=>({}):task({n,codes,W,K}); const pLift=(a,x)=>a/(a+(1-a)*Math.exp(-x)||1); function predict(seed){
  if(seed<0)return {ids:new Int32Array(),waves:[],blocked:0,anchorMs:0,propagateMs:0};
  if(!Number.isInteger(seed)||seed>=n)throw Error('invalid seed');
  const start=performance.now();num14=0;query(seed);const {z,u:unc,cut}=context(seed);gate.begin();
  const after=performance.now();
  if(++epoch===0xffffffff){epoch=1;stamp.fill(0);done.fill(0);mem.fill(0);coreEpoch14.fill(0)}
  let a=0,b=1,t=0,blocked=0,invalid=0;
  coreEpoch14[seed]=epoch;done[seed]=epoch;queue[0]=seed;const waves=[1];
  while(a<b&&b<n){
   const end=b;t++;
   for(;a<end&&b<n;a++){
    const id=queue[a];if(!ready[id])compile(id);
    const lastArc=row[id+1], over=bridge[id];
    for(let k=row[id];k<lastArc+(over?1:0);k++){
     const code=k===lastArc?over:local[k],j=code>>>12,w=code&4095;
     if(!w||done[j]===epoch)continue;
     if(!valid[j]){invalid++;blocked++;done[j]=epoch;continue}
     let cs=0;
     if(stamp[j]!==epoch){
       const base=direct?0:post[codes[j]],v=cs=dot(seed,j);
       const u=1/(1+Math.exp((threshold-v)*4/Math.max(.05,1-threshold)));
       if(direct){cached[j]=u;memory14[j]=gate.decay}
       else {
       const score=base*base/(base*base+(1-base)*(1-base));
       const p=.75*score+.25*u;cached[j]=pLift(p,(1-2*cut)*(1-2*z)*Math.min(1,2*base));
       if(!memory14[j]){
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
       }
       // Context is evaluated only once. No receiver can spike before contact.
       corr[j]=gates[0];amplitude[j]=weights[3];branch[j]=0;
       if(stage>=2){
        const src=codes[seed],dst=codes[j],start=src*K,ix=start+dst;
        const Q=wide[ix]/255,P=W[ix]/255,e=Q+P*(1-Q),G=weights[3];
        // The addressed synapse modifies the amplitude of the arriving volley.
        // The receiver parameter instead acts once on first contact, independently of current.
        const drive=Q*(1-P)*gates[1]+P*(1-Q)*gates[2]+P*Q*gates[3]+e*plastic[ix];
        amplitude[j]=2*G/(1+Math.exp(-2*drive/G));
        if(stage>=3)corr[j]=e*localBias[dst];
        if(stage===4){
         let sum=0,count=0;
         for(let p=0;p<12;p++){
          const b=codes[adj[12*j+p]];
          if(b){sum+=wide[start+b];count++}
         }
         const H=P*(1-sum/(255*(count||1)));
         branch[j]=1/(1+Math.exp(-(mixing[0]+mixing[1]*H+mixing[dst+2])));
        }
       }
       readout14[num14++]=j; stamp[j]=epoch;
       if(fixed){mem[j]=t;mass[j]=old[j]=0}
     }
     let state;
     if(fixed){
       if(mem[j]!==t){old[j]=mem[j]===t-1?mass[j]:0;mass[j]=0;mem[j]=t}
       const p=cached[j];mass[j]+=w/4095;
       state=p<1/3?-1:mass[j]+old[j]>=Math.max(1,3-3*p)?1:0;
     }else state=gate.push(j,t,cached[j],cs,gate.first(j)&&gate.required(cached[j],cs,j)<0?0:dot(id,j),w/4095);
     if(state<0){done[j]=epoch;blocked++;continue}
     if(!state)continue;
     coreEpoch14[j]=epoch;done[j]=epoch;queue[b++]=j
    }
   }
   if(b>end)waves.push(b)
  }
  const events=gate.stats();events.invalid=invalid;
  // Quiescent soma readout. Only senders on the causal frontier are visible,
  // all readouts share one time step and no readout becomes an axon.
  const core=b;
  let stopped14=0,wait14=0;
  for(let i=0;i<num14;i++){
    const j=readout14[i];
    if(coreEpoch14[j]===epoch)continue;
    let mass=1,total=2;
    for(let k=0;k<12;k++){
     const v=adj[12*j+k];if(!valid[v])continue;
     const w=(1+dot(v,j))*.5;
     if(coreEpoch14[v]===epoch)mass+=w;
     total+=w
    }
    const r=mass/total,logit=Math.log(mass/(total-mass)),cs=dot(seed,j);
    const source=direct?cached[j]:W[codes[seed]*K+codes[j]]/255;
    if(read14[0]+read14[1]*(2*source-1)+read14[2]*logit+read14[3]*cs>=0){
      if(done[j]===epoch)stopped14++;else wait14++;
      queue[b++]=j
    }
  }
  if(b>core)waves.push(b);
  events.terminal=b-core;events.terminalStop=stopped14;events.terminalWait=wait14;
  events.stop-=stopped14;events.wait-=wait14;blocked-=stopped14;
  return {ids:queue.slice(0,b),waves,blocked,events,learned:true,seedThreshold:threshold,twoThreshold:low,anchorMs:after-start,propagateMs:performance.now()-after}
 }
 // Materialise the 12 support values only for the inspected source.
 function kernel14(i){
   const out=[];
   for(let k=0;k<12;k++){
     const j=adj[12*i+k],x=xyz[3*j]-xyz[3*i],y=xyz[3*j+1]-xyz[3*i+1],z=xyz[3*j+2]-xyz[3*i+2];
     const inv=1/Math.sqrt(x*x+y*y+z*z||1);
     out.push([x*inv,y*inv,z*inv,edge(i,j)])
   }
   return out
 }
 function hydrate18(bytes){
   // Reconstruction from the original geometric order, including the same-address ring.
   const count=local.length;
   if(bytes.length!==2*count||ready.some(Boolean))return false;
   for(let i=0;i<n;i++){
      const first=row[i],rev=first+12,end=row[i+1]-(far&&codes[i]?1:0);
      for(let j=first;j<rev;j++)local[j]=(adj[12*i+j-first]<<12)|bytes[j]|(bytes[j+count]<<8);
      for(let j=rev;j<end;j++)local[j]=((local[j]>>>1)<<12)|bytes[j]|(bytes[j+count]<<8)
   }
   ready.fill(1);return true
 }
 return {n,hydrate18,d:{row,relay:local,local,dictionary:f,kernel14},predict,finish(){for(let i=0;i<n;i++)if(!ready[i])compile(i)},stats:{mode,threshold,low,median,pos,neg,direction:'bidirectional',kind:'self12',rho:gate.decay,K,edges:row[n],addedEdges:row[n]-12*n}}
}

module.exports={makePure11};
