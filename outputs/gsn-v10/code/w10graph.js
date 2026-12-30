// The reusable scene carries position-nearest indices and physical visibility only.
function prepare(shared,order,cameras){
 const n=order.length,adj=new Uint32Array(n*12),confidence=new Uint8Array(n*15),surface=new Uint8Array(n*15);
 check(shared.adj.length===12*n&&shared.confidence.length===15*n&&shared.surface.length===15*n);
 for(let i=0;i<n;i++){
  const j=order[i];
  for(let k=0;k<12;k++){
   const z=shared.adj[12*i+k],q=i+((z>>>1)^-(z&1));
   adj[12*j+k]=order[q]
  }
  for(let k=0;k<15;k++){
   confidence[n*k+j]=shared.confidence[n*k+i];surface[n*k+j]=shared.surface[n*k+i]
  }
 }
 const picks={};
 for(const c of cameras)if(shared['pick'+c.view])picks[c.view]=shared['pick'+c.view];
 return {n,order,adj,confidence,surface,cameras,picks,permutation:hashOrder(n)}
}
// Stable 2-pass radix sort by multiplicative hash, matching the unsigned 32-bit training order.
function hashOrder(n){
 let p=new Uint32Array(n),q=new Uint32Array(n);const slots=new Uint32Array(65536);
 for(let i=0;i<n;i++)p[i]=i;
 for(const shift of [0,16]){
  slots.fill(0);
  for(let i=0;i<n;i++)slots[(Math.imul(p[i],2654435761)>>>shift)&65535]++;
  let offset=0;
  for(let i=0;i<65536;i++){const next=offset+slots[i];slots[i]=offset;offset=next}
  for(let i=0;i<n;i++){const key=(Math.imul(p[i],2654435761)>>>shift)&65535;q[slots[key]++]=p[i]}
  const temp=p;p=q;q=temp
 }
 return p
}
function features(d,n,order){
 const levels=d.codes.length/n,book=Float32Array.from(d.books,halfword);
 check(Number.isInteger(levels)&&levels>0&&book.length===levels*256*32);
 const f=new Float32Array(n*32);
 for(let i=0;i<n;i++){
  const dst=order[i]*32;
  for(let m=0;m<levels;m++){
   const p=32*(256*m+d.codes[m*n+i]);
   for(let k=0;k<32;k+=4){
    f[dst+k]+=book[p+k];f[dst+k+1]+=book[p+k+1];
    f[dst+k+2]+=book[p+k+2];f[dst+k+3]+=book[p+k+3]
   }
  }
  let l=0;for(let k=0;k<32;k++)l+=f[dst+k]**2;
  if(l>0){l=1/Math.sqrt(l);for(let k=0;k<32;k++)f[dst+k]*=l}
 }
 return f
}
function makeTeacher(shared,d,raw,useSimd=true){
 const {n,order,adj,confidence,surface,permutation}=shared;
 check(d.views.length===45&&d.stop.length===417&&d.reliability.length===417);
 const b=new Uint8Array(d.tokens.length+45*n),views=[];
 let read=0,ptr=0,cursor=0,offset=0;
 const winner=new Uint16Array(15*n),vis=new Uint16Array(n),win=new Uint16Array(15*n);
 let maxCol=0;
 for(let v=0;v<15;v++){
  const rows=d.views[3*v],stride=d.views[3*v+1],cols=d.views[3*v+2],len=cols+stride*rows;
  const quality=ptr,dict=ptr+cols,node=ptr+len,c=node+2*n;
  b.set(d.tokens.subarray(read,read+len),ptr);
  b.set(confidence.subarray(n*v,n*(v+1)),c);read+=len;
  for(let j=0;j<n;j++){
   const i=order[j];if(!b[c+i])continue;
   const z=d.label[cursor++];
   b[node+2*i]=z;b[node+2*i+1]=z>>>8;
   winner[v*n+i]=win[15*i+v]=word(b,dict+z*stride);if(win[15*i+v])vis[i]|=1<<v
  }
  views.push({rows,stride,cols,quality,dict,node,c,offset});
  offset+=cols;maxCol=Math.max(maxCol,cols);ptr=c+n
 }
 check(cursor===d.label.length&&ptr===b.length&&read===d.tokens.length);
 const engine=!raw&&useSimd?fastTeacher(d,n,order,b,views,offset):null;
 const f=engine?.f||raw||features(d,n,order);
 const sums=engine?.sums||new Float32Array(offset*32),mass=engine?.mass||new Float32Array(offset);
 check(f.length===n*32);
 if(engine)engine.prepare(surface);
 // Pool camera candidates only from this teacher. A vertex never contributes to its own leave-one-out score.
 else for(const camera of views){
  const {rows,node,c,dict,stride,offset,cols}=camera;
  const tmp=new Float32Array(rows*32),support=new Float32Array(rows);
  for(let i=0;i<n;i++)if(b[c+i]){
   const row=word(b,node+2*i),w=F(b[c+i]/255);
   support[row]+=w;
   for(let j=0;j<32;j+=4){
    const t=32*row+j,s=32*i+j;
    tmp[t]+=F(w*f[s]);tmp[t+1]+=F(w*f[s+1]);tmp[t+2]+=F(w*f[s+2]);tmp[t+3]+=F(w*f[s+3])
   }
  }
  for(let i=0;i<rows;i++)if(support[i]){
   const start=dict+i*stride;
   for(let u=0;u<stride-2;u++){
    let mask=b[start+2+u];
    while(mask){
     const bit=31-Math.clz32(mask),key=8*u+8-bit;mask^=1<<bit;
     if(key>=cols)continue;
     const dest=32*(offset+key);
     mass[offset+key]+=support[i];
     for(let j=0;j<32;j++)sums[dest+j]+=tmp[32*i+j]
    }
   }
  }
 }
 // One directed cycle per non-empty winner and camera. The hash is geometric-ID-only,
 // but every cycle, weight, merge and receive decision is rebuilt for this teacher.
 const far=new Uint32Array(n*15),head=new Int32Array(maxCol),tail=new Int32Array(maxCol);
 for(let v=0;v<15;v++){
  head.fill(-1);tail.fill(-1);
  for(let j=0;j<n;j++){
   const i=permutation[j],k=winner[v*n+i];
   if(!k)continue;
   if(head[k]===-1)head[k]=i;else far[tail[k]*15+v]=(i<<12)|4095;
   tail[k]=i
  }
  for(let j=1;j<maxCol;j++)if(tail[j]!==head[j])far[15*tail[j]+v]=(head[j]<<12)|4095
 }
 const local=new Uint32Array(12*n),relay=engine?.edges||new Uint32Array(27*n),row=engine?.starts||new Uint32Array(n+1),sort=new Uint32Array(27);
 const {xyz,policy}=shared,useSH=policy==='H'||policy==='S';
 const sx=new Float64Array(12),sy=new Float64Array(12),sz=new Float64Array(12);
 let pos=0;
 for(let i=0;i<n;i++){
  let s0=0,s1=0,s2=0,s3=0,d1=0,d2=0,d3=0;
  const offset=12*i;
  for(let k=0;k<12;k++){
   const j=adj[offset+k];
   let w=4095;
   if(useSH||k>=4){
    let mask=vis[i]&vis[j],both=0,equal=0;
    while(mask){
     const v=31-Math.clz32(mask);mask^=1<<v;
     both++;equal+=+(win[15*i+v]===win[15*j+v])
    }
    if(useSH){
     const q=equal/Math.max(1,both);
     const u=xyz[3*j]-xyz[3*i],v=xyz[3*j+1]-xyz[3*i+1],r=xyz[3*j+2]-xyz[3*i+2];
     const inv=1/Math.max(1e-20,Math.sqrt(u*u+v*v+r*r));
     sx[k]=u*inv;sy[k]=v*inv;sz[k]=r*inv;
     s0+=q;s1+=q*sx[k];s2+=q*sy[k];s3+=q*sz[k];
     d1+=sx[k];d2+=sy[k];d3+=sz[k]
    }else w=2048+Math.floor(2047*equal/Math.max(1,both))
   }
   sort[k]=(j<<12)|w
  }
  if(useSH){
   for(let k=4;k<12;k++){
    const x=sx[k],y=sy[k],z=sz[k];
    const q=(s0+s1*x+s2*y+s3*z)/Math.max(1e-20,12+d1*x+d2*y+d3*z);
    sort[k]=(sort[k]&~4095)|(q>1-1.e-10?4095:2048+Math.floor(2047*Math.max(0,q)))
   }
  }
  for(let k=1;k<12;k++){
   const code=sort[k];let a=k;
   while(a&&sort[a-1]>code){sort[a]=sort[a-1];a--}
   sort[a]=code
  }
  for(let k=0;k<12;k++)local[offset+k]=sort[k];
  let r=12;
  for(let k=0;k<15;k++){
   let code=far[i*15+k];if(!code)continue;
   if(useSH){
    const j=code>>>12;
    // Local edges already have their SH estimate (or saturated near link). Never override.
    let already=false;
    for(let l=0;l<12;l++)if(adj[offset+l]===j){already=true;break}
    if(already)continue;
    if(policy==='H'){
     const x=xyz[3*j]-xyz[3*i],y=xyz[3*j+1]-xyz[3*i+1],z=xyz[3*j+2]-xyz[3*i+2];
     const inv=1/Math.max(1e-20,Math.sqrt(x*x+y*y+z*z));
     const q=(s0+inv*(s1*x+s2*y+s3*z))/Math.max(1e-20,12+inv*(d1*x+d2*y+d3*z));
     code=(j<<12)|(q>1-1.e-10?4095:2048+Math.floor(2047*Math.max(0,q)))
    }
   }
   let a=r;while(a&&sort[a-1]>code){sort[a]=sort[a-1];a--}
   sort[a]=code;r++
  }
  for(let a=0;a<r;a++)if(a===r-1||(sort[a]>>>12)!==(sort[a+1]>>>12))relay[pos++]=sort[a];
  row[i+1]=pos
 }
 return new Pulses(n,{calibration:shared.calibration,surface,stats:d.stats,sums,mass,tokens:engine?.tokens||b,dictionary:f,local,relay:relay.subarray(0,pos),row},views,d.stop,d.reliability,engine)
}
