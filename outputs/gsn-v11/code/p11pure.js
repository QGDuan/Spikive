/*
 * GSN. Frozen 3D descriptor + first-order real spherical harmonics + one-beat pulses.
 * No view tables, candidate masks, labels, RGB or vocabulary are read in this decoder.
 * f must be normalized, 32 consecutive float32 entries per original Gaussian ID.
 */
function makePure11({n,xyz,adj},f,mode='adaptive'){
 if(!['fixed','adaptive','dual','isotropic','iso','center','twice','bayes','scale','flat','sameBeat','bayes0'].includes(mode))throw Error('unknown pulse mode');
 if(n<1||n>=1048576||xyz.length!==3*n||adj.length!==12*n||f.length!==32*n)throw Error('3D field dimensions');
 const local=new Uint32Array(n*12),row=new Uint32Array(n+1),queue=new Int32Array(n);
 const N=256,near=new Int32Array(N),nulls=new Int32Array(N);
 const dot=(a,b)=>{let v=0;for(let k=0;k<32;k++)v+=f[32*a+k]*f[32*b+k];return Math.min(1,Math.max(-1,v))};
 const valid=new Uint8Array(n),ready=new Uint8Array(n);
 for(let i=0;i<n;i++){valid[i]=+(dot(i,i)>.5);row[i]=12*i}
 let pos=0,neg=0;
 const bin=v=>Math.min(N-1,Math.floor((v+1)*(N/2)));
 // Fit the angular decision boundary by empirical equal-prior classification
 // of an adjacent pair versus a random pair. Deterministic hash, no user prompts.
 for(let i=0;i<n;i++)if(valid[i]){
  const h=Math.imul(i,2654435761)>>>0,j=adj[12*i+h%12],k=h%n;
  if(valid[j]){near[bin(dot(i,j))]++;pos++}
  if(valid[k]&&k!==i){nulls[bin(dot(i,k))]++;neg++}
 }
 let advantage=0,best=-Infinity,threshold=0;
 for(let k=N/2;k<N;k++){
  advantage+=(nulls[k]/(neg||1)-near[k]/(pos||1));
  if(advantage>best){best=advantage;threshold=(k+1)*2/N-1}
 }
 if(!pos||!neg||threshold>=1)threshold=.85;
 if(mode==='fixed')threshold=.85;
 // Controls retain the old scalar gate and raw angular field. The calibrated
 // branch maps null-like links to zero before forming directional moments.
 const calibrate=mode==='bayes'||mode==='scale'||mode==='flat'||mode==='sameBeat'||mode==='bayes0';
 const context=calibrate||mode==='center';
 const integrate=context||mode==='dual'||mode==='twice'||mode==='iso';
 const delta=1-threshold;
 let low=1-Math.SQRT2*delta;
 let median=0;
 if(calibrate||mode==='twice'||mode==='center'){
  // One extra pulse assigns twice the cost to a missed neighbour. The
  // near and shuffled CDFs are hypotheses about adjacency, never object GT.
  let miss=0,fp=1,risk=Infinity;
  for(let k=0;k<N;k++){
   miss+=near[k]/(pos||1);fp-=nulls[k]/(neg||1);
   const v=(k+1)*2/N-1;
   if(fp>=.5)median=v;
   if(v>=0&&v<=threshold&&mode!=='center'&&2*miss+fp<risk){
    risk=2*miss+fp;low=v
   }
  }
 }
 const needed=new Float32Array(n);
 // Estimate the typical chord-distance scale for THIS query using a bounded
 // sample of Gaussian IDs. It only rescales the seed gate, never the graph.
 function baseline(seed){
  const count=Math.min(n,4096),hist=new Uint32Array(N);
  let used=0;
  for(let i=0;i<count;i++){
   const j=Math.floor((i+.5)*n/count);
   if(j!==seed&&valid[j]){hist[bin(dot(seed,j))]++;used++}
  }
  let m=0;
  for(let k=0;k<N;k++){
   m+=hist[k];if(m>used/2)return k*2/N-1
  }
  return median
 }
 const xx=new Float64Array(12),yy=new Float64Array(12),zz=new Float64Array(12),sim=new Float64Array(12);
 // SH correlation with the positive kernel 1+u·v. Its numerator and
 // normalizer are each a scalar and a first-order direction moment.
 function compile(i){
  ready[i]=1;
  let q0=0,qx=0,qy=0,qz=0,dx=0,dy=0,dz=0;
  for(let k=0;k<12;k++){
   const j=adj[12*i+k],a=xyz[3*j]-xyz[3*i],b=xyz[3*j+1]-xyz[3*i+1],c=xyz[3*j+2]-xyz[3*i+2];
   const r=1/Math.sqrt(a*a+b*b+c*c||1),x=xx[k]=a*r,y=yy[k]=b*r,z=zz[k]=c*r;
   sim[k]=Math.max(0,dot(i,j));
   const s=calibrate&&mode!=='bayes0'?Math.max(0,(sim[k]-threshold)/delta):sim[k];
   dx+=x;dy+=y;dz+=z;q0+=s;qx+=s*x;qy+=s*y;qz+=s*z
  }
  for(let k=0;k<12;k++){
   const j=adj[12*i+k],x=xx[k],y=yy[k],z=zz[k];
   const q=Math.min(1,Math.max(0,(q0+x*qx+y*qy+z*qz)/(12+x*dx+y*dy+z*dz)));
   // The four nearest targets can receive a full impulse. Longer local
   // links must supply enough evidence together in this or the previous beat.
   let w=k<4?4095:Math.floor(4095*(mode==='isotropic'||mode==='iso'?sim[k]:q));
   if(integrate){
    if(sim[k]<threshold)w=0;
    if(k>=4&&mode==='flat'&&w)w=Math.floor(4095*q0/12)
   }
   local[12*i+k]=(j<<12)|w
  }
 }
 row[n]=12*n;
 const done=new Int32Array(n),stamp=new Int32Array(n),now=new Int32Array(n),mass=new Int32Array(n),prev=new Int32Array(n);
 let epoch=0;
 function predict(seed){
  if(seed<0)return {ids:new Int32Array(),waves:[],blocked:0,anchorMs:0,propagateMs:0};
  if(!Number.isInteger(seed)||seed>=n)throw Error('invalid seed');
  const start=performance.now();
  if(epoch===2147483647){epoch=0;stamp.fill(0);done.fill(0)}
  epoch++;
  const ratio=context?(1-baseline(seed))/Math.max(1e-12,1-median):1;
  const T=1-delta*ratio,L=mode==='scale'||mode==='center'?1-(1-low)*ratio:low+T-threshold;
  const tReady=performance.now();
  let a=0,b=1,t=0,blocked=0;
  done[seed]=epoch;queue[0]=seed;const waves=[1];
  while(a<b&&b<n){
   const end=b;t++;
   for(;a<end&&b<n;a++){
    const id=queue[a];if(!ready[id])compile(id);
    for(let k=12*id;k<12*id+12;k++){
     const code=local[k],j=code>>>12,w=code&4095;
     if(done[j]===epoch)continue;
     if(integrate){
      if(!w)continue;
      if(stamp[j]!==epoch){
       const s=dot(seed,j);
       if(!valid[j]||s<L){done[j]=epoch;blocked++;continue}
       // Two distinct source pulses may support a more distant receiver.
       needed[j]=s>=T?4095:Math.ceil(4095*(1+(T-s)/(T-L)))
      }
     }
     if(integrate||w!==4095){
      if(stamp[j]!==epoch||now[j]!==t){
       prev[j]=mode!=='sameBeat'&&stamp[j]===epoch&&now[j]===t-1?mass[j]:0;
       now[j]=t;mass[j]=0;stamp[j]=epoch
      }
      mass[j]+=w;
      if(mass[j]+prev[j]<(integrate?needed[j]:4095))continue
     }
     done[j]=epoch;
     if(integrate||(valid[j]&&dot(seed,j)>=threshold))queue[b++]=j;else blocked++
    }
   }
   if(b>end)waves.push(b)
  }
  return {ids:queue.slice(0,b),waves,blocked,seedThreshold:T,twoThreshold:integrate?L:T,anchorMs:tReady-start,propagateMs:performance.now()-tReady}
 }
 return {n,d:{row,relay:local,local,dictionary:f},predict,finish(){for(let i=0;i<n;i++)if(!ready[i])compile(i)},stats:{mode,threshold,low,median,pos,neg}}
}
if(typeof module!=='undefined'&&module.exports)module.exports.makePure11=makePure11;
