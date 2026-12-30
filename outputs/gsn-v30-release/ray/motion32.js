'use strict';
// Movement only. Resample the strongest *geometric contributors* of the
// last finished native render on a coarse screen lattice. Keep an additional
// deterministic subset of the whole scene for newly exposed surfaces.
// Nothing here feeds hit testing, user exports, learning or graph propagation.
(function(root){
 function direction(R,yaw,pitch){
  const t=Math.cos(pitch),a=-Math.sin(yaw)*t,b=Math.sin(pitch),c=t*Math.cos(yaw);
  return [0,1,2].map(i=>a*R[i]+b*R[i+3]+c*R[i+6])
 }
 function compact(source,args){
  const {ids,w:width,h:height}=source,{vertices,axes,model,camera,shOn,frame,yaw,pitch,owner,w,h}=args;
  const n=vertices.length/3,seen=new Uint32Array(n);
  // Use at most one depth winner for each moving pixel, taken from the
  // actual 3-D renderer. Positions, colours, orientation all come from PLY.
  for(let y=0;y<h;y++){
   const row=Math.floor((y+.5)*height/h)*width;
   for(let x=0;x<w;x++){
    const i=ids[row+Math.floor((x+.5)*width/w)];
    if(i>=0)seen[i]++
   }
  }
  // Large turns expose unseen surfaces. Supplement the previous 3-D
  // depth winners from calibrated depth-ID buffers, never the photographs.
  const {picks,cameras}=args;
  const vertical=camera.K[1]/camera.K[0]*(args.scale32||1),TILE=4;
  const d=direction(camera.R,yaw,pitch);
  const dot=(x,y)=>x[0]*y[0]+x[1]*y[1]+x[2]*y[2];
  const facing=direction(camera.R,source.yaw,source.pitch);
  const field=Math.max(Math.PI/8,Math.atan(camera.size[0]/(2*camera.K[0])));
  const turned=dot(d,facing)<Math.cos(field*.5);
  if(turned){
   const sorted=cameras.map(c=>[dot(d,c.R.slice(6)),c]).sort((a,b)=>b[0]-a[0]);
   for(let j=0;j<sorted.length;j++){
    const c=sorted[j][1],a=picks[c.view];
    if(!a)continue;
    const [cw,ch]=c.size,s=j===0?TILE:j<3?2*TILE-1:4*TILE-1;
    for(let y=0;y<ch;y+=s)for(let x=0;x<cw;x+=s){
     const i=a[y*cw+x];
     if(i>=0)seen[i]++
    }
   }
  }
  // Insert one visible geometric candidate per projected tile. The
  // proposal examines only tangent disks in the loaded field.
  if(turned){
   const {opacity}=model;
   const sn=Math.sin(yaw),cs=Math.cos(yaw),st=Math.sin(pitch),ct=Math.cos(pitch);
   const nx=Math.ceil(w/TILE*1.5),ny=Math.ceil(h/TILE*1.5);
   const selected=new Int32Array(nx*ny),value=new Float32Array(nx*ny);
   const {x:X,y:Y,z:Z,d}=frame;
   for(let i=0,k=0;i<n;i++,k+=3){
    const x=vertices[k]-X,y=vertices[k+1]-Y,z=vertices[k+2]-Z;
    const depth=-ct*sn*x+st*y+ct*cs*z+d;
    if(depth<=.2||opacity[i]<1)continue;
    const f=args.focal/depth;
    const u=(args.dx0+.25*w+f*(cs*x+sn*z))/TILE;
    const v=(args.dy0+.25*h+f*vertical*(st*sn*x+ct*y-st*cs*z))/TILE;
    if(u<0||u>=nx||v<0||v>=ny)continue;
    const j=(v|0)*nx+(u|0);
    const h0=k*2,A=axes[h0],B=axes[h0+1],C=axes[h0+2],D=axes[h0+3],E=axes[h0+4],F=axes[h0+5];
    const a=A*A+B*B+C*C,b=D*D+E*E+F*F,area=f*f*Math.sqrt(a*b);
    const weight=opacity[i]*Math.min(4,.25+area)/depth;
    if(weight>value[j]){selected[j]=i+1;value[j]=weight}
    if(area>4*TILE*TILE)seen[i]++
   }
   for(let j=0;j<selected.length;j++)if(selected[j])seen[selected[j]-1]++
  }

  const background=Math.max(1,Math.ceil(n/(turned?9500:20000)));
  let m=0;
  for(let k=0;k<n;k++)if(seen[k]||k%background===0)m++;
  const xyz=new Float32Array(m*3),dirs=new Float32Array(m*6);
  const rgb=new Float32Array(m*3),opacity=new Uint8Array(m),origin=new Int32Array(m),coverage=new Float32Array(m);
  const {R}=camera,{dc,books}=model.sh;
  const ct=Math.cos(pitch),st=Math.sin(pitch);
  const csx=frame.x+ct*Math.sin(yaw)*frame.d,csy=frame.y-st*frame.d,csz=frame.z-ct*Math.cos(yaw)*frame.d;
  const basis=new Float64Array(15);
  for(let i=0,k=0;i<n;i++){
   if(!seen[i]&&i%background!==0)continue;
   const j=3*i,off=3*k;
   const x=vertices[j],y=vertices[j+1],z=vertices[j+2];
   xyz[off]=x;xyz[off+1]=y;xyz[off+2]=z;origin[k]=i;
   for(let p=0;p<6;p++)dirs[2*off+p]=axes[2*j+p];
   // Preserve a visible footprint, including thin disks that cover most
   // of a sky. Never inflate the geometry in the final frame.
   coverage[k]=Math.sqrt(seen[i]/Math.PI);
   opacity[k]=model.opacity[i];
   let r=dc[j],g=dc[j+1],b=dc[j+2];
   if(shOn){
    const a=x-csx,b0=y-csy,e=z-csz,iv=1/Math.sqrt(a*a+b0*b0+e*e);
    const X=(a*R[0]+b0*R[3]+e*R[6])*iv,Y=(a*R[1]+b0*R[4]+e*R[7])*iv,Z=(a*R[2]+b0*R[5]+e*R[8])*iv;
    const XX=X*X,YY=Y*Y,ZZ=Z*Z,XY=X*Y;
    basis[0]=-.4886025119*Y;basis[1]=.4886025119*Z;basis[2]=-.4886025119*X;
    basis[3]=1.0925484306*XY;basis[4]=-1.0925484306*Y*Z;basis[5]=.3153915653*(2*ZZ-XX-YY);
    basis[6]=-1.0925484306*X*Z;basis[7]=.5462742153*(XX-YY);
    basis[8]=-.5900435899*Y*(3*XX-YY);basis[9]=2.8906114426*XY*Z;
    basis[10]=-.4570457995*Y*(4*ZZ-XX-YY);basis[11]=.3731763326*Z*(2*ZZ-3*(XX+YY));
    basis[12]=-.4570457995*X*(4*ZZ-XX-YY);basis[13]=1.4453057213*Z*(XX-YY);
    basis[14]=-.5900435899*X*(XX-3*YY);
    for(let p=0;p<15;p++){
     const f=basis[p],t=45*i+p;
     r+=f*books[t];g+=f*books[t+15];b+=f*books[t+30]
    }
   }
   rgb[off]=Math.max(0,r)*255;rgb[off+1]=Math.max(0,g)*255;rgb[off+2]=Math.max(0,b)*255;
   k++
  }
  return {owner,stride:1,origin,vertices:xyz,axes:dirs,model:{rgb,opacity,coverage,vertical}}
 }
 root.Motion32={compact}
})(globalThis)
