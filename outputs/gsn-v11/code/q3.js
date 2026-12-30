/*
 * Offline co-firing, no mask gate at inference. GSN. 12 geometric neighbours plus missing reverse arcs, normalized frozen 32-D features.
 * The two thresholds minimize empirical cost against a shuffled background.
 * The incoming potential uses this beat and the immediately previous beat.
 */
function makePure11({n,xyz,adj,codes,W,A,V,kind="co"},f,mode='twice'){
 if(mode!=='twice'||n<1||n>=1048576||xyz.length!==3*n||adj.length!==12*n||f.length!==32*n)throw Error('3D field dimensions or mode');
 const K=Math.sqrt(W.length),far=kind!=='local',soft=kind==='soft',strict=kind==='strict';
 if(!Number.isInteger(K)||codes.length!==n)throw Error('Synapse dimensions');
 const row=new Uint32Array(n+1),queue=new Int32Array(n);
 // Each absent reverse link appears exactly once, after the 12 original targets.
 let reverse=new Uint8Array(n*12);
 for(let i=0;i<n;i++)for(let k=12*i;k<12*i+12;k++){
  const j=adj[k];let seen=false;
  for(let p=12*j;p<12*j+12;p++)if(adj[p]===i){seen=true;break}
  if(!seen){row[j+1]++;reverse[k]=1}
 }
 for(let i=0;i<n;i++)row[i+1]+=row[i]+12+(far&&codes[i]?1:0);
 const local=new Uint32Array(row[n]);let next=row.slice(0,n);
 for(let i=0;i<n;i++)for(let k=12*i;k<12*i+12;k++)if(reverse[k]){
  const j=adj[k];local[(next[j]++)+12]=2*i+(k<12*i+4?1:0)
 }
 reverse=null;next=null;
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
 const attn=true,prior=kind==='bayes'||kind==='cond',post=new Float32Array(K);
 const sq=(i,j)=>{let x=xyz[3*i]-xyz[3*j],y=xyz[3*i+1]-xyz[3*j+1],z=xyz[3*i+2]-xyz[3*j+2];return x*x+y*y+z*z};
 const syn=(a,b)=>W[codes[a]*K+codes[b]]/255;
 const edge=(a,b)=>Math.max(codes[a]&&codes[b]?syn(a,b):0,Math.max(0,(1+dot(a,b))/2));
 function query(seed){
  post.fill(0);
  const num=kind.endsWith('1')?1:kind.endsWith('3')?3:8;
  const best=new Float64Array(num).fill(Infinity),idx=new Int32Array(num);
  let scale=0;
  for(let i=0;i<12;i++)scale+=sq(seed,adj[seed*12+i]);
  scale=scale/12*n/A.length+1e-14;
  for(let i=0;i<A.length;i++){
   const j=A[i];
   if(!valid[j]||!codes[j])continue;
   const r=V[i*K+codes[seed]]/255;
   if(r<=0)continue;
   const m=sq(seed,j)/scale;
   let d=-Math.log(r)+(kind.startsWith('q')?0:Math.log1p(m));
   if(d>best[num-1])continue;
   if(!kind.startsWith('x'))d+=(1-dot(seed,j))/(1-threshold);
   if(kind.startsWith('h'))d+=2*(1-syn(seed,j));
   if(d>=best[num-1])continue;
   let k=num-1;
   while(k>0&&d<best[k-1]){best[k]=best[k-1];idx[k]=idx[k-1];k--}
   best[k]=d;idx[k]=i;
  }
  let tt=0;
  for(let k=0;k<num;k++){
   const w=kind.startsWith('s')?Math.exp(-best[k]):1/(best[k]+1e-6);tt+=w;
   for(let h=1,p=idx[k]*K;h<K;h++)post[h]+=w*V[p+h];
  }
  for(let h=1;h<K;h++)post[h]/=(255*tt||1);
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
   const w=sim[k]<.5?0:k<4?4095:Math.floor(4095*q);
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
   const w=s<.5?0:(encoded&1)?4095:Math.floor(4095*q);
   local[k]=(j<<12)|w;
  }
 }
 const links=kind.startsWith("l")?new Int32Array(n).fill(-1):null;
 if(links){
  const first=new Int32Array(K).fill(-1);
  for(let i=0;i<n;i++)if(valid[i]&&codes[i])first[codes[i]]=i;
  for(let c=1;c<K;c++){
   if(first[c]<0)continue;
   let id=first[c];
   for(let j=1;j<K;j++){
    if(first[j]<0||j===c||W[c*K+j]<128)continue;
    links[id]=first[j];id=local[row[id+1]-1]>>>12;if(id===first[c])break;
   }
  }
 }
 const done=new Int32Array(n),stamp=new Int32Array(n),now=new Int32Array(n),mass=new Int32Array(n),prev=new Int32Array(n),needed=new Uint16Array(n);
 let epoch=0;
 function predict(seed){
  if(seed<0)return {ids:new Int32Array(),waves:[],blocked:0,anchorMs:0,propagateMs:0};
  if(!Number.isInteger(seed)||seed>=n)throw Error('invalid seed');
  const start=performance.now();
  if(attn)query(seed);
  const after=performance.now();
  if(epoch===2147483647){epoch=0;stamp.fill(0);done.fill(0)}
  epoch++;
  let a=0,b=1,t=0,blocked=0;
  done[seed]=epoch;queue[0]=seed;const waves=[1];
  while(a<b&&b<n){
   const end=b;t++;
   for(;a<end&&b<n;a++){
    const id=queue[a];if(!ready[id])compile(id);
    for(let k=row[id]-(links&&links[id]>=0?1:0);k<row[id+1];k++){
     const code=k<row[id]?((links[id]<<12)|4095):local[k],j=code>>>12,w=code&4095;
     if(!w||done[j]===epoch)continue;
     if(stamp[j]!==epoch){
      const paired=codes[seed]&&post[codes[seed]]>0&&codes[j],v=paired?(attn?post[codes[j]]:syn(seed,j)):0;
      const u=dot(seed,j);
      const s=paired?(soft?.5*(v+u-threshold)+.5:v):u;
      if(paired){
       if(!valid[j]||s<(kind.startsWith('d')?1/3:.5)){done[j]=epoch;blocked++;continue}
       needed[j]=kind.startsWith('m')||s>=2/3?4095:Math.ceil(4095*(1+(2/3-s)/(kind.startsWith('d')?1/3:1/6)))
      }else{
       if(codes[seed]&&post[codes[seed]]>0){done[j]=epoch;blocked++;continue}
      if(!valid[j]||s<low){done[j]=epoch;blocked++;continue}
      needed[j]=s>=threshold?4095:Math.ceil(4095*(1+(threshold-s)/(threshold-low)))
      }
     }
     if(stamp[j]!==epoch||now[j]!==t){
      prev[j]=stamp[j]===epoch&&now[j]===t-1?mass[j]:0;
      now[j]=t;mass[j]=0;stamp[j]=epoch
     }
     mass[j]+=w;
     if(mass[j]+prev[j]<needed[j])continue;
     done[j]=epoch;queue[b++]=j
    }
   }
   if(b>end)waves.push(b)
  }
  return {ids:queue.slice(0,b),waves,blocked,seedThreshold:threshold,twoThreshold:low,anchorMs:after-start,propagateMs:performance.now()-after}
 }
 return {n,d:{row,relay:local,local,dictionary:f},predict,finish(){for(let i=0;i<n;i++)if(!ready[i])compile(i)},stats:{mode,threshold,low,median,pos,neg,direction:'bidirectional',kind,K,edges:row[n],addedEdges:row[n]-12*n}}
}
if(typeof module!=='undefined'&&module.exports)module.exports.makePure11=makePure11;
