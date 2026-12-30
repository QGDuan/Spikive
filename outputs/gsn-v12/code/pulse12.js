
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
function makePure11({n,xyz,adj,codes,W,weights,topology,disableFar=false,disableSH=false},f,config='learned-odds'){
 const [mode,style]=config.split('-'),K=Math.sqrt(W.length),far=!disableFar&&style!=='near';
 if(n<1||n>=1048576||xyz.length!==3*n||adj.length!==12*n||f.length!==32*n||codes.length!==n||K!==2048)throw Error('invalid network');
 const gate=makeTime12(weights,n,mode==='fixed'?'learned':mode);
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

 let pos=0,neg=0;
 const bin=v=>Math.min(N-1,Math.floor((v+1)*(N/2)));
 for(let i=0;i<n;i++)if(valid[i]){
  const h=Math.imul(i,2654435761)>>>0,j=adj[12*i+h%12],k=h%n;
  if(valid[j]){near[bin(dot(i,j))]++;pos++}
  if(valid[k]&&k!==i){nulls[bin(dot(i,k))]++;neg++}
 }
 let advantage=0,best=-Infinity,threshold=0;
 for(let k=N/2;k<N;k++){
  advantage+=nulls[k]/(neg||1)-near[k]/(pos||1);
  if(advantage>best){best=advantage;threshold=(k+1)*2/N-1}
 }
 if(!pos||!neg||threshold>=1)threshold=.85;
 let miss=0,fp=1,risk=Infinity,low=0,median=0;
 for(let k=0;k<N;k++){
  miss+=near[k]/(pos||1);fp-=nulls[k]/(neg||1);
  const v=(k+1)*2/N-1;
  if(fp>=.5)median=v;
  if(v>=0&&v<=threshold&&2*miss+fp<risk){risk=2*miss+fp;low=v}
 }

 const syn=(a,b)=>W[codes[a]*K+codes[b]]/255;
 const edge=(a,b)=>Math.max(syn(a,b),.5*(1+dot(a,b)));
 const post=new Float32Array(K);
 const fixed=mode==='fixed',rank=style==='direct';
 function query(seed){
   const p=codes[seed]*K;
   for(let k=1;k<K;k++){
     const ab=W[p+k],aa=W[p+codes[seed]],bb=W[k*K+k];
     const den=Math.max(1,aa+bb);
     post[k]=rank?ab/255:Math.min(1,2*ab/den);
   }
 }
 const xx=new Float64Array(12),yy=new Float64Array(12),zz=new Float64Array(12),sim=new Float64Array(12);
 // Lazily compute the constant and first-degree real SH moments of the
 // direction field. The graph stores each active outgoing edge only once.
 function compile(i){
  ready[i]=1;
  let q0=0,qx=0,qy=0,qz=0,dx=0,dy=0,dz=0;
  for(let k=0;k<12;k++){
   const j=adj[12*i+k],a=xyz[3*j]-xyz[3*i],b=xyz[3*j+1]-xyz[3*i+1],c=xyz[3*j+2]-xyz[3*i+2];
   const r=1/Math.sqrt(a*a+b*b+c*c||1),x=xx[k]=a*r,y=yy[k]=b*r,z=zz[k]=c*r;
   const s=sim[k]=edge(i,j);
   dx+=x;dy+=y;dz+=z;q0+=s;qx+=s*x;qy+=s*y;qz+=s*z
  }
  for(let k=0;k<12;k++){
   const j=adj[12*i+k],x=xx[k],y=yy[k],z=zz[k];
   const q=Math.min(1,Math.max(0,(q0+x*qx+y*qy+z*qz)/(12+x*dx+y*dy+z*dz)));
   const w=sim[k]<.5?0:(disableSH||k<4)?4095:Math.floor(4095*q);
   local[row[i]+k]=(j<<12)|w
  }
  // Reverse arcs query the current source's directional field. A strong
  // incoming rank is inherited only on an added reverse arc.
  for(let k=row[i]+12;k<row[i+1]-(far&&codes[i]?1:0);k++){
   const encoded=local[k],j=encoded>>>1;
   const a=xyz[3*j]-xyz[3*i],b=xyz[3*j+1]-xyz[3*i+1],c=xyz[3*j+2]-xyz[3*i+2];
   const r=1/Math.sqrt(a*a+b*b+c*c||1),x=a*r,y=b*r,z=c*r;
   const q=Math.min(1,Math.max(0,(q0+x*qx+y*qy+z*qz)/(12+x*dx+y*dy+z*dz||1)));
   const s=edge(i,j);
   const w=s<.5?0:(disableSH||(encoded&1))?4095:Math.floor(4095*q);
   local[k]=(j<<12)|w;
  }
 }

 const done=new Uint32Array(n),mem=new Uint32Array(n),stamp=new Uint32Array(n),cached=new Float32Array(n);
 const old=fixed?new Float32Array(n):null,mass=fixed?new Float32Array(n):null;
 let epoch=0;
 function predict(seed){
  if(seed<0)return {ids:new Int32Array(),waves:[],blocked:0,anchorMs:0,propagateMs:0};
  if(!Number.isInteger(seed)||seed>=n)throw Error('invalid seed');
  const start=performance.now();query(seed);gate.begin();
  const after=performance.now();
  if(++epoch===0xffffffff){epoch=1;stamp.fill(0);done.fill(0)}
  let a=0,b=1,t=0,blocked=0,invalid=0;
  done[seed]=epoch;queue[0]=seed;const waves=[1];
  while(a<b&&b<n){
   const end=b;t++;
   for(;a<end&&b<n;a++){
    const id=queue[a];if(!ready[id])compile(id);
    for(let k=row[id];k<row[id+1];k++){
     const code=local[k],j=code>>>12,w=code&4095;
     if(!w||done[j]===epoch)continue;
     if(!valid[j]){invalid++;blocked++;done[j]=epoch;continue}
     let cs=0;
     if(stamp[j]!==epoch){
       const base=post[codes[j]],v=cs=dot(seed,j);
       const u=1/(1+Math.exp((threshold-v)*4/Math.max(.05,1-threshold)));
       const mix=.75*base+.25*u;
       cached[j]=style==='direct'||style==='norm'?base:style==='balanced'?(base+u)/2:
         style==='odds'?base*base/(base*base+(1-base)*(1-base))*.75+u*.25:
         style==='geo'?Math.sqrt(base*mix):
         style==='precision'?Math.sqrt(base*base*mix):
         style==='and'?base*(1+u)/2:
         style==='attenuate'?mix*mix*(3-2*mix):mix;
       stamp[j]=epoch;
       if(fixed){mem[j]=t;mass[j]=old[j]=0}
     }
     let state;
     if(fixed){
       if(mem[j]!==t){old[j]=mem[j]===t-1?mass[j]:0;mass[j]=0;mem[j]=t}
       const p=cached[j];mass[j]+=w/4095;
       state=p<1/3?-1:mass[j]+old[j]>=Math.max(1,3-3*p)?1:0;
     }else state=gate.push(j,t,cached[j],cs,gate.first(j)&&gate.required(cached[j],cs)<0?0:dot(id,j),w/4095);
     if(state<0){done[j]=epoch;blocked++;continue}
     if(!state)continue;
     done[j]=epoch;queue[b++]=j
    }
   }
   if(b>end)waves.push(b)
  }
  const events=gate.stats();events.invalid=invalid;
  return {ids:queue.slice(0,b),waves,blocked,events,learned:true,seedThreshold:threshold,twoThreshold:low,anchorMs:after-start,propagateMs:performance.now()-after}
 }
 return {n,d:{row,relay:local,local,dictionary:f},predict,finish(){for(let i=0;i<n;i++)if(!ready[i])compile(i)},stats:{mode,threshold,low,median,pos,neg,direction:'bidirectional',kind:'self12',rho:gate.decay,K,edges:row[n],addedEdges:row[n]-12*n}}
}
