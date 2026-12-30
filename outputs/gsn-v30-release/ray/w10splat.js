'use strict';
// Direct perspective ray / tangent-plane intersection. All offsets use integer pixel centres.
// The 3-sigma conic sets the low-pass centre. The opacity-dependent conic bounds work only.
(function(host){
// A tangent disk spanning the camera plane projects to an unbounded conic.
// Even then, the physically admissible rays on a scan line occupy a small
// interval. Intersect six conservative half-spaces with the scan line. The
// original test below is still authoritative, including the low-pass disk.
function clipCone(cut0,u0,v0,p,q,depth,near,tmax,w,h,dx,dy,u1,v1) {
 const root=Math.sqrt(tmax),far=depth/near,k=-p*u0-q*v0;
 const au=Math.abs(u0)*(w+Math.abs(dx))+Math.abs(u1)*(h+Math.abs(dy));
 const av=Math.abs(v0)*(w+Math.abs(dx))+Math.abs(v1)*(h+Math.abs(dy));
 // Rounding cushion for all rays of this footprint, not a rendering cutoff.
 const eps=(1+far+au+av+Math.abs(p)*au+Math.abs(q)*av)*4e-12;
 cut0[0]=k;cut0[1]=-k;
 cut0[2]=root*k+u0;cut0[3]=root*k-u0;cut0[4]=root*k+v0;cut0[5]=root*k-v0;
 cut0[6]=root;cut0[7]=far;cut0[8]=eps
}
function clipRow(cut0,w,dx,Uy,Vy,p,q,extents){
 const v=1-p*Uy-q*Vy, r=cut0[6]*v,eps=cut0[8];
 let a=-dx,b=w-1-dx;
 for(let n=0;n<6;n++){
  const k=cut0[n], c=(n<2?n?cut0[7]-v:v:n<4?n===2?r+Uy:r-Uy:n===4?r+Vy:r-Vy)+eps;
  if(k<0)b=Math.min(b,-c/k);
  else if(k>0)a=Math.max(a,-c/k);
  else if(c<0){a=1;b=0;break}
  if(a>b)break
 }
 let lo=a<=b?dx+a-1:w,hi=a<=b?dx+b+1:-1;
 extents[0]=lo;extents[1]=hi;
}

// Project the training sensor's low-pass support onto the viewport. Do not
// scale physical covariance or change the reference-camera hit map. Smaller
// canvases always keep at least one screen pixel as in the CUDA rasterizer.
function sensor29(camera,w,h,isolated){
 const s=camera.trainingSize;
 return !isolated&&s?Math.max(1,Math.min(w/s[0],h/s[1])):1
}
const scratch=new WeakMap();
const bell=Float32Array.from({length:16385},(_,i)=>Math.exp(-i/2048));
const cut=Float64Array.from({length:256},(_,i)=>i?2*Math.log(i):0);
function draw({w,h,focal,dx0,dy0,size,frame,yaw,pitch,model,isolated,ids,vertices,axes,buckets,nextDepth,dominant,accum,idbuf,raster,camera,P=1,lane=0,source=null}){
 const cs=Math.cos(yaw),sn=Math.sin(yaw),ct=Math.cos(pitch),st=Math.sin(pitch);
 const ca=st*sn,cb=st*cs,cc=ct*sn,cd=ct*cs;
 const {x:X,y:Y,z:Z,d}=frame;
 const {sh,opacity}=model;
 const len=isolated&&!source?ids.length:vertices.length/3,near=isolated?Math.max(.001*d,1e-7):.2;
 const fscale=size/3,fx=focal,fy=fx*(camera.K[1]/camera.K[0]);
 const cx=dx0-.5,cy=dy0-.5;
 const filter29=sensor29(camera,w,h,isolated),inv29=2/(filter29*filter29);
 const R=camera.R,csx=X+cc*d,csy=Y-st*d,csz=Z-cd*d;
 const cone=new Float64Array(9),extents=new Float64Array(2);
 const basis=new Float64Array(15),dc=sh.dc,layers=sh.levels,books=sh.books,codes=sh.codes;
 dominant.fill(0);accum.fill(0);idbuf.fill(-1);
 // Stable depth sort on the two 16-bit halves of positive IEEE-754 camera depths.
 let tmp=scratch.get(vertices);
 if(!tmp){
  const z=new Float32Array(vertices.length/3);
  tmp={z,bits:new Uint32Array(z.buffer),order:new Int32Array(z.length)};
  scratch.set(vertices,tmp)
 }
 const {z:depths,bits,order}=tmp;
 buckets.fill(0);
 let count=0;
 for(let k=0;k<len;k++){
  const i=isolated&&!source?ids[k]:k,j=3*i;
  const depth=-cc*(vertices[j]-X)+st*(vertices[j+1]-Y)+cd*(vertices[j+2]-Z)+d;
  if(depth<=near||opacity[i]<1)continue;
  depths[i]=depth;nextDepth[count++]=i;buckets[bits[i]&65535]++
 }
 for(let k=0,sum=0;k<65536;k++){const n=buckets[k];buckets[k]=sum;sum+=n}
 for(let j=0;j<count;j++){const i=nextDepth[j];order[buckets[bits[i]&65535]++]=i}
 buckets.fill(0);
 for(let j=0;j<count;j++)buckets[bits[order[j]]>>>16]++;
 for(let k=0,sum=0;k<65536;k++){const n=buckets[k];buckets[k]=sum;sum+=n}
 for(let j=0;j<count;j++){const i=order[j];nextDepth[buckets[bits[i]>>>16]++]=i}
 for(let l=0;l<count;l++){
  const i=nextDepth[l];
  const j=i*3,k=i*6,x=vertices[j]-X,y=vertices[j+1]-Y,z=vertices[j+2]-Z;
  const depth=-cc*x+st*y+cd*z+d;
  const nx=(cs*x+sn*z)/depth,ny=(ca*x+ct*y-cb*z)/depth;
  const dx=cx+fx*nx,dy=cy+fy*ny,s=fscale/depth;
  const ax=axes[k],ay=axes[k+1],az=axes[k+2],bx=axes[k+3],by=axes[k+4],bz=axes[k+5];
  const p=(-cc*ax+st*ay+cd*az)*s,q=(-cc*bx+st*by+cd*bz)*s;
  const ux=fx*((cs*ax+sn*az)*s-nx*p),uy=fy*((ca*ax+ct*ay-cb*az)*s-ny*p);
  const vx=fx*((cs*bx+sn*bz)*s-nx*q),vy=fy*((ca*bx+ct*by-cb*bz)*s-ny*q);
  const pp=p*p+q*q,cx0=ux*p+vx*q,cy0=uy*p+vy*q;
  if(camera.trainingSize&&1-9*pp===0)continue;
  const c9=1-9*pp>0||camera.trainingSize?9/(1-9*pp):0,mx=dx-c9*cx0,my=dy-c9*cy0;
  const opa=opacity[i],tmax=cut[opa],alpha=opa/255;
  const D=1-tmax*pp,horizon=D<=0,c=horizon?0:tmax/D;
  const mx1=-c*cx0,my1=-c*cy0,x0=dx+mx1,y0=dy+my1;
  const xx=c*(ux*ux+vx*vx)+mx1*mx1,xy=c*(ux*uy+vx*vy)+mx1*my1,yy=c*(uy*uy+vy*vy)+my1*my1;
  const rx=horizon?w*2:Math.sqrt(xx),ry=horizon?h*2:Math.sqrt(yy),r0=filter29*Math.sqrt(tmax*.5);
  if(!horizon&&(Math.max(x0+rx,mx+r0)<0||Math.min(x0-rx,mx-r0)>=w||Math.max(y0+ry,my+r0)<0||Math.min(y0-ry,my-r0)>=h))continue;
  const det=ux*vy-vx*uy;
  if(!det)continue;
  const u0=vy/det,u1=-vx/det,v0=-uy/det,v1=ux/det;
  const slope=yy>0?xy/yy:0,ext=Math.max(0,xx-slope*xy),invY=yy>0?1/yy:0;
  // Reproduce FHGS compute_aabb and getRect. A near tangent may
  // cross the camera plane. Its signed conic centre and tile bounds are
  // still used by CUDA, even if the ray-domain footprint is unbounded.
  const radius=camera.trainingSize?Math.ceil(Math.sqrt(Math.max(.0001,4.5*filter29*filter29,
   c9*(ux*ux+vx*vx)+c9*c9*cx0*cx0,c9*(uy*uy+vy*vy)+c9*c9*cy0*cy0))):0;
  const loX=camera.trainingSize?16*Math.floor((mx-radius)/16):0,hiX=camera.trainingSize?16*Math.floor((mx+radius+15)/16)-1:w-1;
  const loY=camera.trainingSize?16*Math.floor((my-radius)/16):0,hiY=camera.trainingSize?16*Math.floor((my+radius+15)/16)-1:h-1;
  let top=horizon?0:Math.max(0,Math.ceil(Math.min(y0-ry,my-r0))),bot=horizon?h-1:Math.min(h-1,Math.floor(Math.max(y0+ry,my+r0)));
  let red=dc[j],green=dc[j+1],blue=dc[j+2];
  if(layers){
   const a=vertices[j]-csx,b0=vertices[j+1]-csy,e=vertices[j+2]-csz,iv=1/Math.sqrt(a*a+b0*b0+e*e);
   const Xs=(a*R[0]+b0*R[3]+e*R[6])*iv,Ys=(a*R[1]+b0*R[4]+e*R[7])*iv,Zs=(a*R[2]+b0*R[5]+e*R[8])*iv;
   const XX=Xs*Xs,YY=Ys*Ys,ZZ=Zs*Zs,XY=Xs*Ys;
   basis[0]=-.4886025119*Ys;basis[1]=.4886025119*Zs;basis[2]=-.4886025119*Xs;
   basis[3]=1.0925484306*XY;basis[4]=-1.0925484306*Ys*Zs;basis[5]=.3153915653*(2*ZZ-XX-YY);
   basis[6]=-1.0925484306*Xs*Zs;basis[7]=.5462742153*(XX-YY);
   basis[8]=-.5900435899*Ys*(3*XX-YY);basis[9]=2.8906114426*XY*Zs;
   basis[10]=-.4570457995*Ys*(4*ZZ-XX-YY);basis[11]=.3731763326*Zs*(2*ZZ-3*(XX+YY));
   basis[12]=-.4570457995*Xs*(4*ZZ-XX-YY);basis[13]=1.4453057213*Zs*(XX-YY);
   basis[14]=-.5900435899*Xs*(XX-3*YY);
   for(let l=0;l<layers;l++){
    const ptr=codes?45*(l*256+codes[layers*i+l]):45*i;
    for(let m=0;m<15;m++){
     const v=basis[m];red+=v*books[ptr+m];green+=v*books[ptr+m+15];blue+=v*books[ptr+m+30]
    }
   }
  }
  const r=Math.max(0,red)*255,g=Math.max(0,green)*255,bl=Math.max(0,blue)*255;
  top=Math.max(top,loY);bot=Math.min(bot,hiY);
  if(horizon)clipCone(cone,u0,v0,p,q,depth,near,tmax,w,h,dx,dy,u1,v1);
  for(let py=top;py<=bot;py++){
   let row=py;
   if(P>1){
    const block=py>>5,offset=block%P;
    if(offset!==lane){
     py=((block+(lane+P-offset)%P)<<5)-1;
     continue
    }
    row=((block/P|0)<<5)+(py&31)
   }
   const off=py-y0,yy0=py-my,delta=py-dy;
   let lo=w,hi=-1;
   if(horizon){
    clipRow(cone,w,dx,u1*delta,v1*delta,p,q,extents);
    lo=extents[0];hi=extents[1]
   }
   else if(off*off<=yy){
    const c0=x0+slope*off,ex=Math.sqrt(Math.max(0,ext*(1-off*off*invY)));
    lo=c0-ex;hi=c0+ex
   }
   if(Math.abs(yy0)<=r0){lo=Math.min(lo,mx-r0);hi=Math.max(hi,mx+r0)}
   lo=Math.max(0,loX,Math.ceil(lo));hi=Math.min(w-1,hiX,Math.floor(hi));
   const Uy=u1*delta,Vy=v1*delta;
   for(let px=lo;px<=hi;px++){
    const loc=row*w+px,o=loc*4,w0=1-accum[o+3];
    if(w0<=.0001)continue;
    const uu=u0*(px-dx)+Uy,vv=v0*(px-dx)+Vy;
    const denom=1-p*uu-q*vv;
    if(denom<=0||depth<near*denom)continue;
    const rho=Math.min((uu*uu+vv*vv)/(denom*denom),inv29*((px-mx)*(px-mx)+yy0*yy0));
    if(rho>tmax)continue;
    const a=Math.min(.99,alpha*bell[(1024*rho+.5)|0]);
    if(w0*(1-a)<.0001){accum[o+3]=1;continue}
    const mass=a*w0;
    accum[o]+=mass*r;accum[o+1]+=mass*g;accum[o+2]+=mass*bl;accum[o+3]+=mass;
    if(mass>dominant[loc]){dominant[loc]=mass;idbuf[loc]=source?source[i]:i}
   }
  }
 }
 const black29=!isolated&&(camera.trainingSize||camera.nativeBlack);
 for(let j=0;j<raster.length;j+=4){
  const a=accum[j+3],norm=black29?1:a>0?1/a:0;
  raster[j]=accum[j]*norm;raster[j+1]=accum[j+1]*norm;raster[j+2]=accum[j+2]*norm;raster[j+3]=black29?255:a*255
 }
}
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
 const filter29=sensor29(camera,w,h,isolated),inv29=2/(filter29*filter29);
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
  if(camera.trainingSize&&1-9*pp===0)continue;
  const c9=1-9*pp>0||camera.trainingSize?9/(1-9*pp):0,mx=dx-c9*cx0,my=dy-c9*cy0;
  const tmax=cut[opa],D=1-tmax*pp;
  let bits=(1<<P)-1;
  if(D>0){
   const c=tmax/D,mx1=-c*cx0,my1=-c*cy0,x0=dx+mx1,y0=dy+my1;
   const xx=c*(ux*ux+vx*vx)+mx1*mx1,yy=c*(uy*uy+vy*vy)+my1*my1;
   const rx=Math.sqrt(xx),ry=Math.sqrt(yy),r0=filter29*Math.sqrt(tmax*.5);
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
 // For dense SH, evaluate each visible source once, in double precision,
 // before lane packing. Sending the 45-coefficient book to each worker
 // would multiply peak memory and transfer cost by the number of lanes.
 const levels=sh.levels,stored=sh.codes?.length?levels:0,dense=!!levels&&!stored;
 const R=camera.R,csx=X+cc*d,csy=Y-st*d,csz=Z-cd*d;
 const basis=new Float64Array(15),dc=sh.dc,layers=dense?levels:0,books=sh.books,codes=sh.codes;
 const end29=dense?64:52,stride29=end29+1+stored;
 // Bound peak transient storage, including close-ups with large footprints.
 if(pop.reduce((a,b)=>a+b,0)*stride29>48*1048576)return null;
 const packets=Array.from(pop,(n,lane)=>{
  const buf=new ArrayBuffer(n*stride29);
  const vertices=new Float32Array(buf,0,n*3),axes=new Float32Array(buf,12*n,n*6),
    source=new Uint32Array(buf,36*n,n),dc=new (dense?Float64Array:Float32Array)(buf,40*n,n*3),
    opacity=new Uint8Array(buf,end29*n,n),codes=new Uint8Array(buf,(1+end29)*n,stored*n);
  const model={opacity,sh:{dc,levels:stored,books:stored?sh.books:null,codes:stored?codes:null}};
  return {w,h,focal,dx0,dy0,size,frame,yaw,pitch,model,isolated,vertices,axes,camera,source,lane,P}
 });
 pop.fill(0);
 for(let a=0;a<len;a++){
  let bits=mask[a];if(!bits)continue;
  const i=isolated?ids[a]:a,j=3*i,k=6*i;
  let red=dc[j],green=dc[j+1],blue=dc[j+2];
  if(layers){
   const a=vertices[j]-csx,b0=vertices[j+1]-csy,e=vertices[j+2]-csz,iv=1/Math.sqrt(a*a+b0*b0+e*e);
   const Xs=(a*R[0]+b0*R[3]+e*R[6])*iv,Ys=(a*R[1]+b0*R[4]+e*R[7])*iv,Zs=(a*R[2]+b0*R[5]+e*R[8])*iv;
   const XX=Xs*Xs,YY=Ys*Ys,ZZ=Zs*Zs,XY=Xs*Ys;
   basis[0]=-.4886025119*Ys;basis[1]=.4886025119*Zs;basis[2]=-.4886025119*Xs;
   basis[3]=1.0925484306*XY;basis[4]=-1.0925484306*Ys*Zs;basis[5]=.3153915653*(2*ZZ-XX-YY);
   basis[6]=-1.0925484306*Xs*Zs;basis[7]=.5462742153*(XX-YY);
   basis[8]=-.5900435899*Ys*(3*XX-YY);basis[9]=2.8906114426*XY*Zs;
   basis[10]=-.4570457995*Ys*(4*ZZ-XX-YY);basis[11]=.3731763326*Zs*(2*ZZ-3*(XX+YY));
   basis[12]=-.4570457995*Xs*(4*ZZ-XX-YY);basis[13]=1.4453057213*Zs*(XX-YY);
   basis[14]=-.5900435899*Xs*(XX-3*YY);
   for(let l=0;l<layers;l++){
    const ptr=codes?45*(l*256+codes[layers*i+l]):45*i;
    for(let m=0;m<15;m++){
     const v=basis[m];red+=v*books[ptr+m];green+=v*books[ptr+m+15];blue+=v*books[ptr+m+30]
    }
   }
  }
  while(bits){
   const l=31-Math.clz32(bits&-bits);bits&=bits-1;
   const part=packets[l],out=pop[l]++,v=out*3,u=out*6;
   const xyz=part.vertices,tan=part.axes,channel=part.model.sh;
   part.source[out]=i;part.model.opacity[out]=opacity[i];
   xyz[v]=vertices[j];xyz[v+1]=vertices[j+1];xyz[v+2]=vertices[j+2];
   tan[u]=axes[k];tan[u+1]=axes[k+1];tan[u+2]=axes[k+2];tan[u+3]=axes[k+3];tan[u+4]=axes[k+4];tan[u+5]=axes[k+5];
   channel.dc[v]=red;channel.dc[v+1]=green;channel.dc[v+2]=blue;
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

function coverage14({w,h,focal,dx0,dy0,size,frame,yaw,pitch,opacity,isolated,ids,vertices,axes,camera}){
 const n=vertices.length/3,active=new Uint8Array(n);
 for(const id of ids)active[id]=1;
 const nextDepth=new Int32Array(n),buckets=new Int32Array(65536);
 const all=new Float32Array(w*h),selected=new Float32Array(w*h);
 const cs=Math.cos(yaw),sn=Math.sin(yaw),ct=Math.cos(pitch),st=Math.sin(pitch);
 const ca=st*sn,cb=st*cs,cc=ct*sn,cd=ct*cs;
 const {x:X,y:Y,z:Z,d}=frame;

 const len=isolated?ids.length:vertices.length/3,near=isolated?Math.max(.001*d,1e-7):.2;
 const fscale=size/3,fx=focal,fy=fx*(camera.K[1]/camera.K[0]);
 const cx=dx0-.5,cy=dy0-.5;
 const filter29=sensor29(camera,w,h,isolated),inv29=2/(filter29*filter29);
 const R=camera.R,csx=X+cc*d,csy=Y-st*d,csz=Z-cd*d;
 const cone=new Float64Array(9),extents=new Float64Array(2);
 // Stable depth sort on the two 16-bit halves of positive IEEE-754 camera depths.
 let tmp=scratch.get(vertices);
 if(!tmp){
  const z=new Float32Array(vertices.length/3);
  tmp={z,bits:new Uint32Array(z.buffer),order:new Int32Array(z.length)};
  scratch.set(vertices,tmp)
 }
 const {z:depths,bits,order}=tmp;
 buckets.fill(0);
 let count=0;
 for(let k=0;k<len;k++){
  const i=isolated?ids[k]:k,j=3*i;
  const depth=-cc*(vertices[j]-X)+st*(vertices[j+1]-Y)+cd*(vertices[j+2]-Z)+d;
  if(depth<=near||opacity[i]<1)continue;
  depths[i]=depth;nextDepth[count++]=i;buckets[bits[i]&65535]++
 }
 for(let k=0,sum=0;k<65536;k++){const n=buckets[k];buckets[k]=sum;sum+=n}
 for(let j=0;j<count;j++){const i=nextDepth[j];order[buckets[bits[i]&65535]++]=i}
 buckets.fill(0);
 for(let j=0;j<count;j++)buckets[bits[order[j]]>>>16]++;
 for(let k=0,sum=0;k<65536;k++){const n=buckets[k];buckets[k]=sum;sum+=n}
 for(let j=0;j<count;j++){const i=order[j];nextDepth[buckets[bits[i]>>>16]++]=i}
 for(let l=0;l<count;l++){
  const i=nextDepth[l];
  const j=i*3,k=i*6,x=vertices[j]-X,y=vertices[j+1]-Y,z=vertices[j+2]-Z;
  const depth=-cc*x+st*y+cd*z+d;
  const nx=(cs*x+sn*z)/depth,ny=(ca*x+ct*y-cb*z)/depth;
  const dx=cx+fx*nx,dy=cy+fy*ny,s=fscale/depth;
  const ax=axes[k],ay=axes[k+1],az=axes[k+2],bx=axes[k+3],by=axes[k+4],bz=axes[k+5];
  const p=(-cc*ax+st*ay+cd*az)*s,q=(-cc*bx+st*by+cd*bz)*s;
  const ux=fx*((cs*ax+sn*az)*s-nx*p),uy=fy*((ca*ax+ct*ay-cb*az)*s-ny*p);
  const vx=fx*((cs*bx+sn*bz)*s-nx*q),vy=fy*((ca*bx+ct*by-cb*bz)*s-ny*q);
  const pp=p*p+q*q,cx0=ux*p+vx*q,cy0=uy*p+vy*q;
  if(camera.trainingSize&&1-9*pp===0)continue;
  const c9=1-9*pp>0||camera.trainingSize?9/(1-9*pp):0,mx=dx-c9*cx0,my=dy-c9*cy0;
  const opa=opacity[i],tmax=cut[opa],alpha=opa/255;
  const D=1-tmax*pp,horizon=D<=0,c=horizon?0:tmax/D;
  const mx1=-c*cx0,my1=-c*cy0,x0=dx+mx1,y0=dy+my1;
  const xx=c*(ux*ux+vx*vx)+mx1*mx1,xy=c*(ux*uy+vx*vy)+mx1*my1,yy=c*(uy*uy+vy*vy)+my1*my1;
  const rx=horizon?w*2:Math.sqrt(xx),ry=horizon?h*2:Math.sqrt(yy),r0=filter29*Math.sqrt(tmax*.5);
  if(!horizon&&(Math.max(x0+rx,mx+r0)<0||Math.min(x0-rx,mx-r0)>=w||Math.max(y0+ry,my+r0)<0||Math.min(y0-ry,my-r0)>=h))continue;
  const det=ux*vy-vx*uy;
  if(!det)continue;
  const u0=vy/det,u1=-vx/det,v0=-uy/det,v1=ux/det;
  const slope=yy>0?xy/yy:0,ext=Math.max(0,xx-slope*xy),invY=yy>0?1/yy:0;
  // Reproduce FHGS compute_aabb and getRect. A near tangent may
  // cross the camera plane. Its signed conic centre and tile bounds are
  // still used by CUDA, even if the ray-domain footprint is unbounded.
  const radius=camera.trainingSize?Math.ceil(Math.sqrt(Math.max(.0001,4.5*filter29*filter29,
   c9*(ux*ux+vx*vx)+c9*c9*cx0*cx0,c9*(uy*uy+vy*vy)+c9*c9*cy0*cy0))):0;
  const loX=camera.trainingSize?16*Math.floor((mx-radius)/16):0,hiX=camera.trainingSize?16*Math.floor((mx+radius+15)/16)-1:w-1;
  const loY=camera.trainingSize?16*Math.floor((my-radius)/16):0,hiY=camera.trainingSize?16*Math.floor((my+radius+15)/16)-1:h-1;
  let top=horizon?0:Math.max(0,Math.ceil(Math.min(y0-ry,my-r0))),bot=horizon?h-1:Math.min(h-1,Math.floor(Math.max(y0+ry,my+r0)));
  const on=active[i];
  top=Math.max(top,loY);bot=Math.min(bot,hiY);
  if(horizon)clipCone(cone,u0,v0,p,q,depth,near,tmax,w,h,dx,dy,u1,v1);
  for(let py=top;py<=bot;py++){
   const row=py;
   const off=py-y0,yy0=py-my,delta=py-dy;
   let lo=w,hi=-1;
   if(horizon){
    clipRow(cone,w,dx,u1*delta,v1*delta,p,q,extents);
    lo=extents[0];hi=extents[1]
   }
   else if(off*off<=yy){
    const c0=x0+slope*off,ex=Math.sqrt(Math.max(0,ext*(1-off*off*invY)));
    lo=c0-ex;hi=c0+ex
   }
   if(Math.abs(yy0)<=r0){lo=Math.min(lo,mx-r0);hi=Math.max(hi,mx+r0)}
   lo=Math.max(0,loX,Math.ceil(lo));hi=Math.min(w-1,hiX,Math.floor(hi));
   const Uy=u1*delta,Vy=v1*delta;
   for(let px=lo;px<=hi;px++){
    const loc=row*w+px,w0=1-all[loc];
    if(w0<=.0001)continue;
    const uu=u0*(px-dx)+Uy,vv=v0*(px-dx)+Vy;
    const denom=1-p*uu-q*vv;
    if(denom<=0||depth<near*denom)continue;
    const rho=Math.min((uu*uu+vv*vv)/(denom*denom),inv29*((px-mx)*(px-mx)+yy0*yy0));
    if(rho>tmax)continue;
    const a=Math.min(.99,alpha*bell[(1024*rho+.5)|0]);
    if(w0*(1-a)<.0001){all[loc]=1;continue}
    // All Gaussians attenuate incident light, including unselected occluders.
    // Only the selected surfaces accumulate in the visible coverage channel.
    const mass=a*w0;
    all[loc]+=mass;
    if(on)selected[loc]+=mass
   }
  }
 }
 return selected
}

host.W10={draw,coverage14};
if(typeof module!=='undefined'&&module.exports)module.exports=host.W10
})(globalThis);
