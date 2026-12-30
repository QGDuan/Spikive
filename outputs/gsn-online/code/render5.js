// Orthographic preview of oriented Gaussian surfels. Use two projected
// tangent axes, camera-space depth order and transmittance. RGB is DC only.
// Render point centers during an active drag, refine the full view at rest.
const falloff=Float32Array.from({length:6145},(_,i)=>Math.exp(-i/1024));
function surfaces(c,R,w,h,bx,by,zoom,ctx){
 const n=c.length/11,scale=zoom*Math.min(w,h)*.448;
 const x0=Math.cos(bx),x1=Math.sin(bx),y0=Math.cos(by),y1=Math.sin(by);
 const B=new Float64Array(9);
 for(let i=0;i<3;i++){
  const t=x0*R[i+6]-x1*R[i];
  B[i]=scale*(x0*R[i]+x1*R[i+6]);
  B[3+i]=scale*(y0*R[i+3]-y1*t);
  B[6+i]=y1*R[i+3]+y0*t
 }
 const z=new Float32Array(n),idx=new Uint32Array(n);
 for(let i=0;i<n;i++){
  const j=11*i;idx[i]=i;z[i]=B[6]*c[j]+B[7]*c[j+1]+B[8]*c[j+2]
 }
 idx.sort((a,b)=>z[a]-z[b]);
 const image=ctx.createImageData(w,h),d=image.data,buffer=new Float32Array(4*w*h),rgba=new Uint8Array(c.buffer);
 for(const i of idx){
  const j=11*i;
  const x=B[0]*c[j]+B[1]*c[j+1]+B[2]*c[j+2]+w*.5,y=B[3]*c[j]+B[4]*c[j+1]+B[5]*c[j+2]+h*.5;
  const ax=B[0]*c[j+4]+B[1]*c[j+5]+B[2]*c[j+6],ay=B[3]*c[j+4]+B[4]*c[j+5]+B[5]*c[j+6];
  const ux=B[0]*c[j+7]+B[1]*c[j+8]+B[2]*c[j+9],uy=B[3]*c[j+7]+B[4]*c[j+8]+B[5]*c[j+9];
  const a=ax*ax+ux*ux+.38,b=ay*ay+uy*uy+.38,t=ax*ay+ux*uy,inv=.5/(a*b-t*t);
  const rx=Math.sqrt(12*a),ry=Math.sqrt(12*b),opacity=c[j+10];
  const minx=Math.max(0,Math.ceil(x-rx)),maxx=Math.min(w-1,Math.floor(x+rx)),miny=Math.max(0,Math.ceil(y-ry)),maxy=Math.min(h-1,Math.floor(y+ry));
  if(minx>maxx||miny>maxy||opacity<.00392)continue;
  const p=4*(j+3),r=rgba[p],g=rgba[p+1],blue=rgba[p+2];
  for(let v=miny;v<=maxy;v++){
   let dy=v-y,dy2=a*dy*dy,t2=2*t*dy;
   for(let u=minx;u<=maxx;u++){
    let k=4*(w*v+u);
    if(buffer[k+3]>.998)continue;
    const dx=u-x,E=inv*(b*dx*dx-t2*dx+dy2);
    if(E>=6||E<0)continue;
    const A=(1-buffer[k+3])*opacity*falloff[(E*1024)|0];
    buffer[k]+=r*A;buffer[k+1]+=g*A;buffer[k+2]+=blue*A;buffer[k+3]+=A
   }
  }
 }
 for(let i=0;i<d.length;i+=4){
  const t=buffer[i+3];if(t<.001)continue;
  d[i]=buffer[i]/t;d[i+1]=buffer[i+1]/t;d[i+2]=buffer[i+2]/t;d[i+3]=255*t
 }
 ctx.putImageData(image,0,0)
}
