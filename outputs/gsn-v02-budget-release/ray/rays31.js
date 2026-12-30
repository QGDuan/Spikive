'use strict';
// Ray coordinates use the exact full raster, never a temporary motion image.
// CV convention. Pixel centre (x+.5, y+.5), X right, Y down, Z forward.
const Rays31=(()=>{
 function validate(ray){
   const {size,K,R,T,x,y}=ray;
   if(![[size,2],[K,4],[R,9],[T,3]].every(([a,n])=>a?.length===n&&a.every(Number.isFinite))||
      !size.every(v=>Number.isInteger(v)&&v>0)||!Number.isInteger(x)||!Number.isInteger(y)||
      x<0||x>=size[0]||y<0||y>=size[1]||K[0]<=0||K[1]<=0)throw Error('点击射线与当前相机不匹配');
   return ray
 }
 function photo(camera,x,y){
   const {size,K,R,T}=camera;
   return validate({size:[...size],K:[...K],R:[...R],T:[...T],x,y})
 }
 function viewport(camera,projection,frame,yaw,pitch,x,y){
   const {R,T,K}=camera,{w,h,dx0,dy0,focal,scale32=1}=projection;
   const c=Math.cos(yaw),s=Math.sin(yaw),b=Math.cos(pitch),a=Math.sin(pitch);
   const V=[c,0,s, a*s,b,-a*c, -b*s,a,b*c];
   const out=[],shift=[T[0]-frame.x,T[1]-frame.y,T[2]-frame.z],t=[];
   for(let i=0;i<3;i++){
    const r=i*3;
    for(let j=0;j<3;j++)out.push(V[r]*R[j]+V[r+1]*R[3+j]+V[r+2]*R[6+j]);
    t.push(V[r]*shift[0]+V[r+1]*shift[1]+V[r+2]*shift[2]+(i===2?frame.d:0))
   }
   return validate({size:[w,h],K:[focal,focal*scale32*K[1]/K[0],dx0,dy0],R:out,T:t,x,y})
 }
 function resolve(rows,data,n){
   const ids=data.resolved_ids;
   if(!Array.isArray(ids)||ids.length!==rows.length||new Set(ids).size!==ids.length||
      ids.some(k=>!Number.isInteger(k)||k<0||k>=n))throw Error('射线返回的高斯行号无效或重复');
   return rows.map((r,i)=>{
    const id=ids[i],rawId=r.point.rawId31??r.id,point={...r.point,rawId};
    if(point.screen)point.seed=id;
    if(point.surface32)point.surface32={...point.surface32,row:id};
    return {...r,id,rawId,point}
   })
 }
 // An exact click is authoritative at its source pose even if the
 // resolved contributor is subdominant in the old nearest-row buffer.
 function same(a,b){
    return !!a&&!!b&&['size','K','R','T'].every(k=>a[k].every((v,j)=>v===b[k][j]))
 }
 return {photo,viewport,resolve,validate,same}
})();
if(typeof module!=='undefined'&&module.exports)module.exports=Rays31;
