// Pack visible Gaussian records, preserving input order. Each worker owns
// every P-th band of 32 scanlines. No cross-origin isolation is required.
// Depth, SH, alpha and ID tests are evaluated with the original precision.
(function(host){
'use strict';
const cut=Float64Array.from({length:256},(_,i)=>i?2*Math.log(i):0);
function split({w,h,focal,dx0,dy0,size,frame,yaw,pitch,model,isolated,ids,vertices,axes,camera},P){
 const cs=Math.cos(yaw),sn=Math.sin(yaw),ct=Math.cos(pitch),st=Math.sin(pitch);
 const ca=st*sn,cb=st*cs,cc=ct*sn,cd=ct*cs;
 const {x:X,y:Y,z:Z,d}=frame;
 const {sh,opacity}=model;
 const len=isolated?ids.length:vertices.length/3,near=isolated?Math.max(.001*d,1e-7):.2;
 const fscale=size/3,fx=focal,fy=fx*(camera.K[1]/camera.K[0]);
 const cx=dx0-.5,cy=dy0-.5;
 const mask=new Uint8Array(len),pop=new Uint32Array(P);
 for(let a=0;a<len;a++){
  const i=isolated?ids[a]:a,j=i*3,k=i*6,x=vertices[j]-X,y=vertices[j+1]-Y,z=vertices[j+2]-Z;
  const depth=-cc*x+st*y+cd*z+d,opa=opacity[i];
  if(depth<=near||opa<1)continue;
  const nx=(cs*x+sn*z)/depth,ny=(ca*x+ct*y-cb*z)/depth;
  const dx=cx+fx*nx,dy=cy+fy*ny,s=fscale/depth;
  const ax=axes[k],ay=axes[k+1],az=axes[k+2],bx=axes[k+3],by=axes[k+4],bz=axes[k+5];
  const p=(-cc*ax+st*ay+cd*az)*s,q=(-cc*bx+st*by+cd*bz)*s;
  const ux=fx*((cs*ax+sn*az)*s-nx*p),uy=fy*((ca*ax+ct*ay-cb*az)*s-ny*p);
  const vx=fx*((cs*bx+sn*bz)*s-nx*q),vy=fy*((ca*bx+ct*by-cb*bz)*s-ny*q);
  const pp=p*p+q*q,cx0=ux*p+vx*q,cy0=uy*p+vy*q;
  const c9=1-9*pp>0?9/(1-9*pp):0,mx=dx-c9*cx0,my=dy-c9*cy0;
  const tmax=cut[opa],D=1-tmax*pp;
  let bits=(1<<P)-1;
  if(D>0){
   const c=tmax/D,mx1=-c*cx0,my1=-c*cy0,x0=dx+mx1,y0=dy+my1;
   const xx=c*(ux*ux+vx*vx)+mx1*mx1,yy=c*(uy*uy+vy*vy)+my1*my1;
   const rx=Math.sqrt(xx),ry=Math.sqrt(yy),r0=Math.sqrt(tmax*.5);
   if(Math.max(x0+rx,mx+r0)<0||Math.min(x0-rx,mx-r0)>=w||Math.max(y0+ry,my+r0)<0||Math.min(y0-ry,my-r0)>=h)continue;
   const top=Math.max(0,Math.ceil(Math.min(y0-ry,my-r0))),bot=Math.min(h-1,Math.floor(Math.max(y0+ry,my+r0)));
   if(bot<top)continue;
   const first=top>>5,last=bot>>5;
   if(last-first+1<P){
    const m=((1<<(last-first+1))-1)<<(first%P);
    bits=(m|(m>>P))&bits
   }
  }
  mask[a]=bits;
  while(bits){const l=31-Math.clz32(bits&-bits);pop[l]++;bits&=bits-1}
 }
 const levels=sh.levels,stored=sh.codes?.length?levels:0;
 // Bound peak transient storage, including close-ups with large footprints.
 if(pop.reduce((a,b)=>a+b,0)*(53+stored)>48*1048576)return null;
 const packets=Array.from(pop,(n,lane)=>{
  const buf=new ArrayBuffer(n*(53+stored));
  const vertices=new Float32Array(buf,0,n*3),axes=new Float32Array(buf,12*n,n*6),
    source=new Uint32Array(buf,36*n,n),dc=new Float32Array(buf,40*n,n*3),
    opacity=new Uint8Array(buf,52*n,n),codes=new Uint8Array(buf,53*n,stored*n);
  const model={opacity,sh:{dc,levels,books:sh.books,codes:stored?codes:null}};
  return {w,h,focal,dx0,dy0,size,frame,yaw,pitch,model,isolated,vertices,axes,camera,source,lane,P}
 });
 pop.fill(0);
 for(let a=0;a<len;a++){
  let bits=mask[a];if(!bits)continue;
  const i=isolated?ids[a]:a,j=3*i,k=6*i;
  while(bits){
   const l=31-Math.clz32(bits&-bits);bits&=bits-1;
   const part=packets[l],out=pop[l]++,v=out*3,u=out*6;
   const xyz=part.vertices,tan=part.axes,channel=part.model.sh;
   part.source[out]=i;part.model.opacity[out]=opacity[i];
   xyz[v]=vertices[j];xyz[v+1]=vertices[j+1];xyz[v+2]=vertices[j+2];
   tan[u]=axes[k];tan[u+1]=axes[k+1];tan[u+2]=axes[k+2];tan[u+3]=axes[k+3];tan[u+4]=axes[k+4];tan[u+5]=axes[k+5];
   channel.dc[v]=sh.dc[j];channel.dc[v+1]=sh.dc[j+1];channel.dc[v+2]=sh.dc[j+2];
   for(let t=0;t<stored;t++)channel.codes[stored*out+t]=sh.codes[stored*i+t]
  }
 }
 return packets
}
function compose(w,h,parts,raster,idbuf){
 const P=parts.length;
 for(let row=0;row<h;row+=32){
  const k=row>>5,p=parts[k%P],s=(k/P|0)*32*w,t=s+Math.min(h-row,32)*w;
  idbuf.set(p.idbuf.subarray(s,t),row*w);
  raster.set(p.raster.subarray(s*4,t*4),4*row*w)
 }
}
host.Bands13={split,compose};
if(typeof module==='object'&&module.exports)module.exports=host.Bands13;
})(globalThis);
