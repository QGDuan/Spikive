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
