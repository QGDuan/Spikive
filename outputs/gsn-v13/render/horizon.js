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
