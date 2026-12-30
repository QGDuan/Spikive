"""Adapt the established direction-basis and reverse-edge implementation; remove all former response tables."""
from pathlib import Path
z=Path(__file__).resolve().parents[1]
source=(z.parent/'gsn-v11/code/spike11.js').read_text()
def part(a,b):return source[source.index(a):source.index(b,source.index(a))]
out="""/* Frozen features and a freshly learned, model-local synaptic matrix. */
function makePure11({n,xyz,adj,codes,W,weights},f,config='learned'){
 const [mode,style]=config.split('-'),K=Math.sqrt(W.length),far=style!=='near';
 if(n<1||n>=1048576||xyz.length!==3*n||adj.length!==12*n||f.length!==32*n||codes.length!==n||K!==2048)throw Error('invalid network');
 const gate=makeTime12(weights,n,mode==='fixed'?'learned':mode);
"""+part(' const row=new',' // A has')+"""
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
"""+part(' const xx=new',' const done=new')+"""
 const done=new Uint32Array(n),mem=new Uint32Array(n),stamp=new Uint32Array(n),cached=new Float32Array(n);
 const old=fixed?new Float32Array(n):null,mass=fixed?new Float32Array(n):null;
 let epoch=0;
 function predict(seed){
  if(seed<0)return {ids:new Int32Array(),waves:[],blocked:0,anchorMs:0,propagateMs:0};
  if(!Number.isInteger(seed)||seed>=n)throw Error('invalid seed');
  const start=performance.now();query(seed);gate.begin();
  const after=performance.now();
  if(++epoch===0xffffffff){epoch=1;stamp.fill(0);done.fill(0)}
  let a=0,b=1,t=0,blocked=0;
  done[seed]=epoch;queue[0]=seed;const waves=[1];
  while(a<b&&b<n){
   const end=b;t++;
   for(;a<end&&b<n;a++){
    const id=queue[a];if(!ready[id])compile(id);
    for(let k=row[id];k<row[id+1];k++){
     const code=local[k],j=code>>>12,w=code&4095;
     if(!w||done[j]===epoch)continue;
     if(!valid[j]){blocked++;done[j]=epoch;continue}
     if(stamp[j]!==epoch){
       const base=post[codes[j]],v=dot(seed,j);
       const u=1/(1+Math.exp((threshold-v)*4/Math.max(.05,1-threshold)));
       cached[j]=style==='mixed'?.75*base+.25*u:style==='balanced'?(base+u)/2:base;
       stamp[j]=epoch;
       if(fixed){mem[j]=t;mass[j]=old[j]=0}
     }
     let state;
     if(fixed){
       if(mem[j]!==t){old[j]=mem[j]===t-1?mass[j]:0;mass[j]=0;mem[j]=t}
       const p=cached[j];mass[j]+=w/4095;
       state=p<1/3?-1:mass[j]+old[j]>=Math.max(1,3-3*p)?1:0;
     }else state=gate.push(j,t,cached[j],gate.usesCos&&gate.first(j)?dot(seed,j):0,dot(id,j),w/4095);
     if(state<0){done[j]=epoch;blocked++;continue}
     if(!state)continue;
     done[j]=epoch;queue[b++]=j
    }
   }
   if(b>end)waves.push(b)
  }
  const events=gate.stats();
  return {ids:queue.slice(0,b),waves,blocked,events,learned:true,seedThreshold:threshold,twoThreshold:low,anchorMs:after-start,propagateMs:performance.now()-after}
 }
"""+source[source.index(' return {n,d:{row,'):].split("if(typeof module")[0].replace("kind:'attention3'","kind:'self12',rho:gate.decay")
(z/'code/pulse12.js').write_text(out)
