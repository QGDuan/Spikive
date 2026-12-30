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
const F=Math.fround;
function check(ok,reason='场景数据不完整'){if(!ok)throw Error(reason)}
function decodeArrays(meta,bytes){
 const types={'|i1':Int8Array,'<i2':Int16Array,'|u1':Uint8Array,'<u2':Uint16Array,'<f4':Float32Array,'<f8':Float64Array,'<i4':Int32Array,'<u4':Uint32Array};
 check(bytes.length===meta.raw);
 const o={};
 for(const [key,[off,t,n,trans]] of Object.entries(meta.map)){
  const T=types[t],size=T.BYTES_PER_ELEMENT;
  check(T&&off>=0&&n>=0&&off+n*size<=bytes.length);
  if(!trans&&size===1){o[key]=bytes.subarray(off,off+n);continue}
  const a=o[key]=new T(n),dest=new Uint8Array(a.buffer);
  if(!trans)dest.set(bytes.subarray(off,off+size*n));
  else for(let c=0;c<size;c++)for(let j=0;j<n;j++)dest[j*size+c]=bytes[off+c*n+j];
 }
 return o
}
function halfword(h){
 const exponent=(h>>10)&31;
 return ((h&32768)?-1:1)*(exponent?(1024+(h&1023))*2**(exponent-25):(h&1023)*2**(-24))
}
// All angular and log-scale inputs in the web geometry are bytes.
// Precompute their double-precision values once per geometry decode.
const angle13=(()=>{
 const f=fn=>Float64Array.from({length:256},(_,i)=>fn(i));
 return {
  azc:f(i=>Math.cos(i*Math.PI/128)),azs:f(i=>Math.sin(i*Math.PI/128)),
  thc:f(i=>Math.cos(i*Math.PI/510)),ths:f(i=>Math.sin(i*Math.PI/510)),
  rzc:f(i=>Math.cos(i*Math.PI/256)),rzs:f(i=>Math.sin(i*Math.PI/256))
 }
})();

function decodeModel(g){
 const {order,range,shape,dcrange,shcodes,shbooks}=g,n=order.length;
 const xyz=new Float32Array(n*3),rgb=new Uint8ClampedArray(n*3),dc=new Float32Array(n*3);
 const tangent=new Float32Array(6*n),opacity=new Uint8Array(n);
 const r13=Float64Array.from({length:256},(_,i)=>Math.exp(range[0]+i*range[1]));
 const q13=Float64Array.from({length:256},(_,i)=>Math.exp(-i*range[2]));
 const levels=shcodes.length/n,books=Float32Array.from(shbooks,halfword),codes=new Uint8Array(n*levels);
 check(Number.isInteger(levels)&&books.length===levels*256*45&&shape.length===6*n);
 for(let j=0;j<n;j++){
  const i=order[j],k=6*i;
  for(let a=0;a<3;a++){
   const idx=3*(j>>7)+a;
   xyz[3*i+a]=g.xyz0[idx]+g.xyz[3*j+a]*g.xyz1[idx];
   dc[3*i+a]=dcrange[0]+dcrange[1]*g.dc[a*n+j];
   rgb[3*i+a]=255*dc[3*i+a]
  }
  for(let l=0;l<levels;l++)codes[levels*i+l]=shcodes[n*l+j];
  const az=shape[3*n+j],theta=shape[4*n+j],turn=shape[5*n+j];
  const r=r13[shape[j]],q=r*q13[shape[n+j]];
  const cp=angle13.azc[az],sp=angle13.azs[az],ct=angle13.thc[theta],st=angle13.ths[theta],c=angle13.rzc[turn],s=angle13.rzs[turn];
  tangent[k]=r*(-c*sp-s*cp*ct);tangent[k+1]=r*(c*cp-s*sp*ct);tangent[k+2]=r*s*st;
  tangent[k+3]=q*(s*sp-c*cp*ct);tangent[k+4]=q*(-s*cp-c*sp*ct);tangent[k+5]=q*c*st;
  opacity[i]=shape[2*n+j]
 }
 return {xyz,rgb:new Uint8Array(rgb.buffer),tangent,opacity,sh:{dc,books,codes,levels}}
}
// Differences are applied to a fresh copy of the immutable RGB lattice.
// Geometry is quantized on that lattice. Pixel hits use full precision source IDs.
function corrected(base,key,patch,absolute=false){
 const a=base.slice();
 if(!patch)return a;
 const idx=patch[key+'Run'],d=patch[key+'Val'];check(idx.length===d.length);
 let pos=-1;
 for(let k=0;k<idx.length;k++){
  pos+=idx[k];check(pos>=0&&idx[k]!==0&&pos<a.length);
  a[pos]=absolute?d[k]:a[pos]+d[k]
 }
 return a
}
function poseModel(base,patch){
 if(!patch)return decodeModel(base);
 const g={...base};
 for(const key of ['shape','xyz','dc'])g[key]=corrected(base[key],key,patch);
 return decodeModel(g)
}
// A scene's base splats are immutable. Only bytes touched by the selected
// teacher's correction stream are decoded again. Keep the order and arithmetic
// of decodeModel exactly, including rounding every DC output before RGB.
function corrected14(g,pristine,p){
 const {order,range,dcrange}=g,n=order.length;
 const xyz=pristine.xyz.slice(),tangent=pristine.tangent.slice(),opacity=pristine.opacity.slice();
 const dc=pristine.sh.dc.slice(),rgb=new Uint8ClampedArray(pristine.rgb);
 const shape=corrected(g.shape,'shape',p);
 const r13=Float64Array.from({length:256},(_,i)=>Math.exp(range[0]+i*range[1]));
 const q13=Float64Array.from({length:256},(_,i)=>Math.exp(-i*range[2]));
 let z=-1;
 check(p.xyzRun.length===p.xyzVal.length&&p.dcRun.length===p.dcVal.length);
 for(let a=0;a<p.xyzRun.length;a++){
  z+=p.xyzRun[a];check(p.xyzRun[a]&&z<n*3);
  const j=(z/3)|0,b=z%3,off=(j>>7)*3+b;
  xyz[3*order[j]+b]=g.xyz0[off]+((g.xyz[z]+p.xyzVal[a])&65535)*g.xyz1[off]
 }
 z=-1;
 for(let a=0;a<p.dcRun.length;a++){
  z+=p.dcRun[a];check(p.dcRun[a]&&z<n*3);
  const dest=3*order[z%n]+((z/n)|0);
  dc[dest]=dcrange[0]+dcrange[1]*((g.dc[z]+p.dcVal[a])&255);
  rgb[dest]=255*dc[dest]
 }
 z=-1;
 for(let a=0;a<p.shapeRun.length;a++){
  z+=p.shapeRun[a];
  const j=z%n,i=order[j],k=6*i;
  if(z>=2*n&&z<3*n){opacity[i]=shape[z];continue}
  const az=shape[3*n+j],theta=shape[4*n+j],turn=shape[5*n+j];
  const r=r13[shape[j]],q=r*q13[shape[n+j]];
  const cp=angle13.azc[az],sp=angle13.azs[az],ct=angle13.thc[theta],st=angle13.ths[theta],c=angle13.rzc[turn],s=angle13.rzs[turn];
  tangent[k]=r*(-c*sp-s*cp*ct);tangent[k+1]=r*(c*cp-s*sp*ct);tangent[k+2]=r*s*st;
  tangent[k+3]=q*(s*sp-c*cp*ct);tangent[k+4]=q*(-s*cp-c*sp*ct);tangent[k+5]=q*c*st
 }
 return {xyz,rgb:new Uint8Array(rgb.buffer),tangent,opacity,sh:{dc,books:pristine.sh.books.slice(),codes:pristine.sh.codes.slice(),levels:pristine.sh.levels}}
}
function camera14({xyz,tangent},{R,T,view}){
 const n=xyz.length/3,vertices=new Float32Array(3*n),axes=new Float32Array(6*n);
 const [r0,r1,r2,r3,r4,r5,r6,r7,r8]=R, [tx,ty,tz]=T;
 for(let i=0;i<n;i++){
  const j=3*i,x=xyz[j],y=xyz[j+1],z=xyz[j+2];
  vertices[j]=r0*x+r1*y+r2*z+tx;
  vertices[j+1]=r3*x+r4*y+r5*z+ty;
  vertices[j+2]=r6*x+r7*y+r8*z+tz;
  const k=6*i;
  for(let a=k;a<k+6;a+=3){
   const b=tangent[a],c=tangent[a+1],e=tangent[a+2];
   axes[a]=r0*b+r1*c+r2*e;
   axes[a+1]=r3*b+r4*c+r5*e;
   axes[a+2]=r6*b+r7*c+r8*e
  }
 }
 return {vertices,axes,view}
}
function transfer14(m){
 const {xyz,rgb,opacity,tangent,sh,initial14:c,render14:r}=m;
 const buffers=[xyz.buffer,rgb.buffer,opacity.buffer,tangent.buffer,sh.dc.buffer,sh.codes.buffer,sh.books.buffer];
 if(c)buffers.push(c.vertices.buffer,c.axes.buffer);
 if(r)buffers.push(r.vertices.buffer,r.axes.buffer,r.model.sh.dc.buffer,r.model.sh.codes.buffer,r.model.sh.books.buffer,r.model.opacity.buffer);
 return buffers
}
function prime14(m,cam){
 if(!cam)return m;
 const c=m.initial14=camera14(m,cam);
 const {sh,opacity}=m;
 // Allocate the renderer's copy here so the UI only forwards ownership.
 m.render14={vertices:c.vertices.slice(),axes:c.axes.slice(),camera:cam,model:{opacity:opacity.slice(),sh:{dc:sh.dc.slice(),books:sh.books.slice(),codes:sh.codes.slice(),levels:sh.levels}}};
 return m
}

function posePicks(common,patch){
 const picks={};
 for(const c of common.cameras){
  const ids=common.picks[c.view];
  check(ids?.length===c.size[0]*c.size[1]);
  picks[c.view]=corrected(ids,'pick'+c.view,patch,true)
 }
 return picks
}
function prepare(shared,order,cameras){
 const n=order.length,adj=new Uint32Array(n*12),picks={};
 check(shared.adj.length===12*n);
 for(let i=0;i<n;i++){
  const j=order[i];
  for(let k=0;k<12;k++){
   const z=shared.adj[12*i+k],q=i+((z>>>1)^-(z&1));
   adj[12*j+k]=order[q]
  }
 }
 for(const c of cameras)if(shared['pick'+c.view])picks[c.view]=shared['pick'+c.view];
 return {n,order,adj,cameras,picks,topology:topology12(adj,n,order)}
}
// For a content-matched local PLY keep the original 32-D row and center for propagation.
// Browser-visible splats retain the same compressed display path.
async function native11(file,m){
 const web=file.size===m.webBytes, offset=web?m.offset:2893;
 check(web||file.size===m.n*440+2893);
 const width=web?93:110, end=offset+width*m.n*4;
 const a=new Float32Array(await file.slice(offset,end).arrayBuffer());
 const readout=web?new Uint8Array(await file.slice(end).arrayBuffer()):null;
 const xyz=new Float32Array(3*m.n), f=new Float32Array(m.n*32);
 for(let i=0;i<m.n;i++){
  const u=width*i,b=32*i;let norm=0;
  for(let j=0;j<3;j++)xyz[i*3+j]=a[u+j];
  for(let j=0;j<32;j++){const x=a[u+61+j];f[b+j]=x;norm+=x*x}
  if(!web&&norm>0){const factor=1/Math.sqrt(norm);for(let j=0;j<32;j++)f[b+j]*=factor}
 }
 return {xyz,f,readout}
}
// Only the selected neurons are read. Unseen points never contribute an intercept.
function pooled11(f,ids){
 const start=performance.now(),mean=new Float64Array(32);let count=0;
 for(const id of ids){
  let s=0;
  for(let k=0;k<32;k++){const x=f[32*id+k];mean[k]+=x;s+=x*x}
  if(s>0)count++
 }
 if(count)for(let k=0;k<32;k++)mean[k]/=count;
 return {mean:Float32Array.from(mean),seen:count,ms:performance.now()-start}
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
 return {directions,weights,sh,active,target,kernel:d.kernel14(seed)}
}

const vector12Bytes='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';
let vectorModule12;
function vector12(d,n,order){
 const levels=d.codes.length/n;
 check(levels===16&&d.books.length===levels*256*32&&order.length===n);
 try{
  vectorModule12??=new WebAssembly.Module(Uint8Array.from(atob(vector12Bytes),x=>x.charCodeAt(0)));
  const ptr=131072,cb=ptr+4*n,code=cb+d.books.length*4,base=code+d.codes.length;
  const pages=Math.ceil((base+128*n)/65536);
  const memory=new WebAssembly.Memory({initial:pages,maximum:pages});
  const api=new WebAssembly.Instance(vectorModule12,{env:{memory}}).exports;
  new Uint32Array(memory.buffer,ptr,n).set(order);
  const books=new Float32Array(memory.buffer,cb,d.books.length);
  for(let j=0;j<books.length;j++)books[j]=halfword(d.books[j]);
  new Uint8Array(memory.buffer,code,d.codes.length).set(d.codes);
  api.expand(n,ptr,code,cb,levels,base);
  return {f:new Float32Array(memory.buffer,base,n*32),path:'SIMD'}
 }catch(err){
  return {f:features(d,n,order),path:'JS'}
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
  function required(p,cs,delta=0) {
    if (mode==='posterior') return p>=.5 ? 0 : -1;
    const base = bias + prior*(2*p-1) + pair*cs + delta;
    return base>=0 ? 0 : base+gain>0 ? -base/(base+gain) : -1;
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
  function push(j,t,p,cs,ce,sh,delta=0) {
    events++;
    if (stamp[j]!==epoch) {
      stamp[j]=epoch;touched++;last[j]=t;now[j]=old[j]=0;
      need[j]=required(p,cs,delta);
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
    if (now[j]+old[j]>=need[j]) {cross++;return 2}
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
function makePure11({read14,beta01=null,histogram14,n,xyz,adj,codes,W,weights,topology,disableFar=false,disableSH=false},f,config='learned-odds'){
 const [mode,style]=config.split('-'),K=Math.sqrt(W.length),far=!disableFar&&style!=='near';
 if(style!=='odds')throw Error('unsupported synapse configuration');
 if(n<1||n>=1048576||xyz.length!==3*n||adj.length!==12*n||f.length!==32*n||codes.length!==n||K!==2048)throw Error('invalid network');
 if(beta01!==null)check(beta01.length===96&&beta01.every(Number.isFinite),'接收端权重异常');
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
 const syn=(a,b)=>W[codes[a]*K+codes[b]]/255;
 const edge=(a,b)=>Math.max(syn(a,b),.5*(1+dot(a,b)));
 const post=new Float32Array(K);
 const fixed=mode==='fixed',rank=style==='direct';
 const query=query14({n,codes,W,f,K,valid,adj,dot,threshold,post},"reciprocal");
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
 const context=task({n,codes,W,K}); const pLift=(a,x)=>a/(a+(1-a)*Math.exp(-x)||1); function predict(seed){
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
    for(let k=row[id];k<row[id+1];k++){
     const code=local[k],j=code>>>12,w=code&4095;
     if(!w||done[j]===epoch)continue;
     if(!valid[j]){invalid++;blocked++;done[j]=epoch;continue}
     let cs=0,adjust01=0;
     if(stamp[j]!==epoch){
       const base=post[codes[j]],v=cs=dot(seed,j);
       const u=1/(1+Math.exp((threshold-v)*4/Math.max(.05,1-threshold)));
       const score=base*base/(base*base+(1-base)*(1-base));
       const p=.75*score+.25*u;cached[j]=pLift(p,(1-2*cut)*(1-2*z)*Math.min(1,2*base));
       // Mean squared distance from seed to the field minus squared distance to j.
       // Only paid once per reached neuron. Keep the W14 terminal readout intact.
       if(beta01)for(let k=0;k<32;k++){
         const r=f[j*32+k];
         adjust01+=beta01[k]*(beta01[64+k]-r*r+2*f[seed*32+k]*(r-beta01[32+k]))
       }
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
       readout14[num14++]=j; stamp[j]=epoch;
       if(fixed){mem[j]=t;mass[j]=old[j]=0}
     }
     let state;
     if(fixed){
       if(mem[j]!==t){old[j]=mem[j]===t-1?mass[j]:0;mass[j]=0;mem[j]=t}
       const p=cached[j];mass[j]+=w/4095;
       state=p<1/3?-1:mass[j]+old[j]>=Math.max(1,3-3*p)?1:0;
     }else state=gate.push(j,t,cached[j],cs,gate.first(j)&&gate.required(cached[j],cs,adjust01)<0?0:dot(id,j),w/4095,adjust01);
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
    const source=W[codes[seed]*K+codes[j]]/255;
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
// These arrays hold a model's measured co-firing statistics and leaky membrane coefficients.
// The only shared graph information is geometric connectivity. Cached structures must not hold learned links.
function unpackSynapse12(pack,n,order,meta){
 const K=2048;
 check(pack.cells.length===n&&pack.perm.length===K&&pack.gain.length===K*K&&pack.temporal.length===5);
 const codes=new Uint16Array(n),W=new Uint8Array(K*K),p=pack.perm;
 for(let i=0;i<n;i++)codes[order[i]]=p[pack.cells[i]];
 const table=Uint8Array.from({length:meta.levels+1},(_,i)=>Math.round(255*i/meta.levels));
 for(let i=0;i<K;i++){
  const dest=K*p[i],src=K*i;
  for(let j=0;j<K;j++)W[dest+p[j]]=table[pack.gain[src+j]]
 }
 check(pack.end14?.length===4&&pack.end14.every(Number.isFinite),'终端参数不完整');
 return {codes,W,weights:Array.from(pack.temporal),read14:Array.from(pack.end14)};
}
// V0.1-M. No address code, lookup table, auxiliary classifier or fallback.
function makeDirect01({n,xyz,adj,direct01},f){
 const {query,key,bias,w12,params}=direct01;
 const [scale,inv,rho,gain,ticks,rank]=params;
 check(n>0&&n<1048576&&xyz.length===3*n&&adj.length===12*n&&f.length===32*n&&
       query.length===n*16&&key.length===n*16&&bias.length===3*n&&w12.length===12*n&&
       params.length===6&&params.every(Number.isFinite)&&scale>0&&inv>0&&rho>=0&&rho<=1&&gain>=0&&rank===16&&ticks===3,'直连参数不完整');
 const row=new Uint32Array(n+1),relay=new Uint32Array(12*n);
 const local=new Float32Array(12*n),ready=new Uint8Array(n);
 for(let i=0;i<=n;i++)row[i]=12*i;
 for(let k=0;k<relay.length;k++){
   if(adj[k]>=n||w12[k]>4095)throw Error('局部突触索引有误');
   relay[k]=(adj[k]<<12)|w12[k]
 }
 // Use a small cache for the feature modulation. Its contents are independent
 // of click history. All click-dependent state is reset on every call.
 function compile(i){
   if(ready[i])return;
   for(let p=row[i];p<row[i+1];p++){
     let a=0;
     const j=adj[p];
     for(let l=0;l<32;l++)a+=f[i*32+l]*f[j*32+l];
     local[p]=(relay[p]&4095)/4095*.5*(1+Math.min(1,Math.max(-1,a)))
   }
   ready[i]=1
 }
 function dot(i,j){
   let sum=0;
   for(let l=0;l<16;l++)sum+=query[i*16+l]*key[j*16+l];
   return scale*sum
 }
 function kernel14(i){
   const axes=[];
   for(let p=row[i];p<row[i+1];p++){
     const j=adj[p],dx=xyz[3*j]-xyz[3*i],dy=xyz[3*j+1]-xyz[3*i+1],dz=xyz[3*j+2]-xyz[3*i+2];
     const sq=dx*dx+dy*dy+dz*dz,len=Math.sqrt(sq)||1;
     const current=dot(i,j)+bias[3*i+2]*Math.log(sq*inv+1e-8);
     axes.push([dx/len,dy/len,dz/len,Math.max(0,Math.tanh(current))])
   }
   return axes
 }
 const state=new Uint8Array(n),u=new Float32Array(n),trace=new Float32Array(n);
 const queue=new Int32Array(n),last=new Uint8Array(n),pending=new Int32Array(n),arrive=new Float32Array(n);
 function predict(seed){
   if(!Number.isInteger(seed)||seed<0||seed>=n)throw Error('无效的高斯编号');
   const start=performance.now(),waves=[1];
   const x=xyz[3*seed],y=xyz[3*seed+1],z=xyz[3*seed+2],b=bias[3*seed],a=bias[3*seed+2];
   let end=1,begin=0,same=0,cross=0,wait=0,recycled=0,maxGap=0,events=n-1;
   state.fill(0);last.fill(0);trace.fill(0);arrive.fill(0);
   queue[0]=seed;state[seed]=1;
   for(let j=0;j<n;j++){
     if(j===seed)continue;
     const dx=xyz[3*j]-x,dy=xyz[3*j+1]-y,dz=xyz[3*j+2]-z;
     u[j]=dot(seed,j)+b+bias[j*3+1]+a*Math.log((dx*dx+dy*dy+dz*dz)*inv+1e-8);
     if(u[j]>0){queue[end++]=j;state[j]=1;same++}
   }
   const first=end-1;waves.push(end);
   const after=performance.now();
   // Two buffers per tick. Only earlier ticks can influence a new spike.
   for(let t=1;t<=ticks&&begin<end;t++){
     let count=0;
     for(let h=begin;h<end;h++){
       const i=queue[h];compile(i);
       for(let p=row[i];p<row[i+1];p++){
         const j=adj[p],w=local[p];if(state[j]||w<=0)continue;
         if(!arrive[j])pending[count++]=j;
         arrive[j]+=w;events++
       }
     }
     begin=end;
     for(let h=0;h<count;h++){
       const j=pending[h],now=arrive[j],gap=t-last[j];
       arrive[j]=0;
       if(last[j]){recycled++;maxGap=Math.max(maxGap,gap)}
       else wait++;
       const m=now+trace[j]*(gap===1?rho:rho**gap);
       trace[j]=m;last[j]=t;
       if(u[j]+gain*m/(1+m)>0){
         if(u[j]+gain*now/(1+now)>0)same++;else cross++;
         queue[end++]=j;state[j]=1;wait--
       }
     }
     if(end>begin)waves.push(end)
   }
   const stop=n-end-wait;
   return {ids:queue.slice(0,end),waves,events:{first,same,cross,wait,stop,events,touched:n-1,recycled,maxGap,decay:rho,invalid:0,terminal:0,terminalWait:0,terminalStop:0},
     blocked:stop,learned:true,seedThreshold:0,twoThreshold:0,anchorMs:after-start,propagateMs:performance.now()-after}
 }
 return {n,d:{row,relay,local:relay,kernel14,dictionary:f,direct01:true},predict,finish(){},
   stats:{mode:'direct01',kind:'direct01',rho,gain,ticks,threshold:0,low:0,edges:12*n,addedEdges:0}}
}

async function loadJoint01(p,progress){
 check(((p.mode==='joint01'&&['v0.1','v0.0-wb'].includes(p.version))||(p.mode==='direct01'&&p.version==='v0.1-m'))&&p.graphSha===p.sha&&p.n>0,'权重来源无效');
 async function packet(d){
   check(/^[a-f0-9]{64}$/.test(d.sha)&&d.parts.length>0&&d.parts.every((x,i)=>x===p.scene+'-'+d.sha.slice(0,20)+'-'+i+'.bin'&&/^[a-zA-Z0-9_-]+\.bin$/.test(x)),'权重索引有误');
   return decodeArrays(d,new Uint8Array(await W10read(d,'joint01/','auto',progress)))
 }
 const [z,shared]=await Promise.all([packet({...p,packed:p.packedNet||p.packed}),p.shared?packet(p.shared):null]);
 if(p.mode==='direct01'){
   check(Object.keys(z).sort().join(',')==='bias,key,params,query,w12'&&!shared?.W&&!shared?.codes,'直连模型含有额外输入');
   return {...(shared||{}),direct01:z}
 }
 check(z.W.length===4194304&&z.codes.length===p.n&&z.temporal.length===5&&z.end14.length===4&&z.beta01.length===96,'联合权重尺寸有误');
 return {...(shared||{}),codes:z.codes,W:z.W,weights:Array.from(z.temporal),read14:Array.from(z.end14),beta01:z.beta01}
}
if(typeof module!=='undefined'&&module.exports)module.exports={makeDirect01,loadJoint01,decodeArrays,prepare,makePure11,features,decodeModel,pooled11,poseModel,posePicks,synapse,vector12,unpackSynapse12,topology12};
else{
 importScripts('cache12.js','graph18.js','multi29.js');
 let common,net,manifest,previous,progress,total;
 const desktop=navigator.deviceMemory>=8;
 const post=(m,t=[])=>self.postMessage(m,t);
 let geometryThread14,source14,cachedGeometry14;
 function discard14(){
  geometryThread14?.terminate();geometryThread14=source14=null
 }
 function split14(){
  if(typeof Worker!=='function'||!desktop||!(navigator.hardwareConcurrency>=4))return null;
  try{return geometryThread14||=new Worker('decode12.js')}catch{return null}
 }
 function offload14(g,patch,token,cam){
  const separate=split14();
  if(!separate)return Promise.resolve(poseModel(g,patch));
  return new Promise((resolve,reject)=>{
   separate.onmessage=({data})=>data.error||data.type==='error'?reject(Error(data.error||data.message)):resolve(data);
   separate.onmessageerror=()=>reject(Error('invalid geometry message'));
   separate.onerror=e=>{e.preventDefault();reject(Error('geometry worker unavailable'))};
   separate.postMessage({type:'appearance14',base:source14===token?null:g,patch,token,cam});
   source14=token
  }).catch(()=>{discard14();return poseModel(g,patch)})
 }
 function appearance14(q){
  if(q.base)cachedGeometry14={key:q.token,g:q.base,pristine:decodeModel(q.base)};
  const g=cachedGeometry14;
  check(g&&g.key===q.token);
  const model=prime14(corrected14(g.g,g.pristine,q.patch),q.cam);
  post(model,transfer14(model))
 }

 const frozen14={};
 async function load(key,priority){
  const m=manifest[key];check(m&&m.n>0&&m.n<1048576&&m.raw<256e6&&m.parts.every(p=>/^[a-z0-9-]+\.bin$/.test(p)));
  const raw=await W10read(m,'data10/',priority,size=>{progress+=size;post({type:'progress',done:progress,total})});
  return decodeArrays(m,new Uint8Array(raw))
 }
 async function configure(q){
  const {scene,teacher}=q;
  const first=q.type==='load';
  const tag=scene+'-'+teacher,base=scene+'-gs',geo=scene+'-geo',pose=tag+'-pose',syn=tag+'-syn';
  if(q.manifest)manifest=q.manifest;
  const m=manifest[tag],s=manifest[syn];
  check(manifest[pose].teacher===teacher&&m.teacher===teacher&&s.teacher===teacher&&s.featureSha===m.featureSha&&s.n===m.n);
  const joint=q.joint;
  check(joint?teacher==='sam2'&&!q.file&&!joint.shared&&joint.version===q.decoder&&joint.scene===scene&&joint.n===m.n:(!q.decoder||q.decoder==='v0.0'),'选择的网络与场景不一致');
  const synSha=joint?joint.sha:s.sha;
  const key=tag+'@'+m.sha+'/'+synSha+'/'+manifest[pose].sha+'/'+manifest[base].sha+'/'+manifest[geo].sha;
  const cam=q.cameras?.find(c=>c.view===q.view14);
  // Only a verified compressed field in the matching order may reuse its
  // two empirical histograms. PLYs and all other inputs recompute them.
  const dict=frozen14[tag];
  const histogram14=!q.file&&self.crypto?.subtle&&dict?.field===m.sha&&dict.appearance===manifest[base].sha&&dict.adjacency===manifest[geo].sha?dict.values:null;
  const cached=!first&&!q.file&&common?.scene===scene&&(net?.key===key||previous?.key===key)?(net?.key===key?net:previous):null;
  previous=!first&&desktop&&net?.key?net:null;
  net=null;progress=0;

  const useFile=!!q.file,webFile=useFile&&q.file.size===m.webBytes;
  const link18=Graph18[tag];
  const ok18=!joint&&!useFile&&!cached&&self.crypto?.subtle&&link18?.input.every(([k,v])=>manifest[k]?.sha===v);
  const edges18=ok18?W10read(link18,'','auto').catch(()=>null):null;
  total=(first?manifest[base].packed+manifest[geo].packed:0)+(cached?0:manifest[pose].packed+(joint||s).packed+(webFile?0:m.packed));
  if(!first)check(common?.scene===scene);
  const start=performance.now(),timing={};
  // Begin all resources without sequential cache/network round trips. Decode the appearance before the graph.
  if(cam&&!cached)split14();
  const baseTask=first?load(base,'high'):Promise.resolve(common.base);
  const patchTask=cached?Promise.resolve(cached.patch):load(pose,'high');
  const visual=Promise.all([baseTask,patchTask]).then(async([g,patch])=>{
   const t=performance.now(),owner14=q.file?null:key;
   // A cached network and its exact display data are always evicted separately.
   // Reuse only if both independently match the incoming teacher identity.
   if(cached&&q.display14===key&&cached.center14){
    post({type:'cloud',teacher,owner14,reuse14:true});
    timing.appearance=performance.now()-t;
    return {g,patch,xyz:cached.center14}
   }
   const model=cam?await offload14(g,patch,manifest[base].sha,cam):poseModel(g,patch);
   const copy=model.xyz.slice();
   post({type:'cloud',teacher,owner14,...model},transfer14(model));
   timing.appearance=performance.now()-t;
   return {g,patch,xyz:copy};
  });
  const baseGraph=first?Promise.all([baseTask,load(geo,'auto')]).then(([g,x])=>{
    const t=performance.now();
    const a=prepare(x,g.order,q.cameras);
    a.base=g;a.scene=scene;
    timing.geometry=performance.now()-t;
    return a;
  }):Promise.resolve(common);
  const synapseTask=cached?null:joint?loadJoint01(joint,size=>{progress+=size;post({type:'progress',done:progress,total})}):Promise.all([baseTask,load(syn,'auto')]).then(([g,x])=>{
    const t=performance.now(),out=unpackSynapse12(x,m.n,g.order,s);timing.synapse=performance.now()-t;return out
  });
  const ownTask=q.file?native11(q.file,m):null;
  const fieldTask=cached||webFile?null:Promise.all([baseTask,load(tag,'auto')]).then(([g,x])=>{
    const t=performance.now(),rows=useFile?null:vector12(x,m.n,g.order);
    timing.field=performance.now()-t;return {rows,readout:teacher==='radio'?x.readout.slice():new Uint8Array()}
  });
  const [vis,graph,link,own,pack]=await Promise.all([visual,baseGraph,synapseTask,ownTask,fieldTask]);
  const t=performance.now();
  common=graph;
  common.xyz=own?.xyz||vis.xyz;
  if(cached)net=cached;
  else{
   if(joint){
     const digest=async v=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',v)),x=>x.toString(16).padStart(2,'0')).join('');
     check(await digest(pack.rows.f)===joint.featureSha,'冻结特征与权重不匹配')
   }
   if(link.direct01){
     check(q.decoder==='v0.1-m','直连模型标识不匹配');
     net=makeDirect01({n:m.n,xyz:common.xyz,adj:common.adj,...link},pack.rows.f)
   }else net=makePure11({histogram14,n:m.n,xyz:common.xyz,adj:common.adj,topology:common.topology,...link},own?.f||pack.rows.f,'learned-'+s.style);

   if(edges18){
     const edgeBuffer=await edges18;
     if(edgeBuffer&&net.hydrate18(new Uint8Array(edgeBuffer)))timing.fixedEdges18=true;
   }
   net.center14=common.xyz;net.teacher=teacher;net.key=useFile?null:key;net.patch=vis.patch;
   net.head=teacher==='radio'?(own?.readout||pack.readout):new Uint8Array();net.engine=useFile?'file':pack.rows.path
  }
  check(net.head?.length===(teacher==='radio'?264836:0));
  const head=net.head.slice().buffer,picks=posePicks(common,vis.patch);
  timing.initialize=performance.now()-t;timing.total=performance.now()-start;
  post({type:'loaded',teacher,cached:!!cached,engine:net.engine,policy:net.stats,head,native:useFile,n:m.n,picks,setupMs:timing.initialize,timing,synapseSha:synSha},[head,...Object.values(picks).map(v=>v.buffer)]);
 }
 self.onmessage=async({data:q})=>{
  try{
   if(q.type==='appearance14'){appearance14(q);return}
   if(q.type==='park'){discard14();previous=null;return}
   if(q.type==='load'||q.type==='teacher'){await configure(q);return}
   check(net&&net.teacher===q.teacher,'请等候当前模型载入');
   if(q.type==='features'){const f=net.d.dictionary.slice();post({type:'features',teacher:q.teacher,features:f},[f.buffer]);return}
   check(q.type==='click');
   const rows=q.prompts||[{id:q.seed,label:1}],start=performance.now();
   const out=predictMany29(net,rows),stop=performance.now();
   const seed=rows.filter(r=>r.label).at(-1).id;
   const pooled=pooled11(net.d.dictionary,out.ids);
   const fan=branch29(net,common.xyz,seed,out,rows,synapse);
   post({type:'result',ticket:q.ticket,...out,pooled,seed,teacher:q.teacher,ms:stop-start,
     synapse:fan,synapseMs:performance.now()-stop-pooled.ms},[out.ids.buffer])
  }catch(e){post({type:'error',ticket:q.ticket,message:e.message})}
 }
}
