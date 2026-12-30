const vec=(v,n)=>{if(!v||v.length!==n||!Array.from(v).every(Number.isFinite))throw Error('invalid vector');return v};
const dot=(v,w)=>v[0]*w[0]+v[1]*w[1]+v[2]*w[2];
const cross=(v,w)=>[v[1]*w[2]-v[2]*w[1],v[2]*w[0]-v[0]*w[2],v[0]*w[1]-v[1]*w[0]];
const unit=v=>{let r=Math.hypot(...v);if(!(r>1e-12&&Number.isFinite(r)))throw Error('degenerate ray basis');return Array.from(v,x=>x/r)};
function cameraOf(q,registry,reference){
 if(!q||typeof q!=='object')throw Error('expected camera or ray');
 if('view'in q){
   const c=registry.get(q.view);
   if(!c||!Number.isFinite(q.x)||!Number.isFinite(q.y)||q.x<0||q.y<0||q.x>=c.size[0]||q.y>=c.size[1])throw Error('pixel outside camera');
   if(reference&&(!Number.isInteger(q.x)||!Number.isInteger(q.y)))throw Error('integer pixel required');
   return c
 }
 if(reference)throw Error('fixed ID reference does not support a new pose');
 if('origin'in q){
   const o=vec(q.origin,3),f=unit(vec(q.direction,3)),up=unit(vec(q.up,3));
   const r=unit(cross(f,up)),d=cross(f,r);
   if(!(q.fx>0&&q.fy>0&&Number.isFinite(q.fx)&&Number.isFinite(q.fy)))throw Error('explicit focal lengths required');
   return {R:[...r,...d,...f],T:[-dot(r,o),-dot(d,o),-dot(f,o)],K:[q.fx,q.fy,.5,.5]}
 }
 const R=Array.from(vec(q.R,9)),T=vec(q.T,3),K=vec(q.K,4);
 const r=R.slice(0,3),d=R.slice(3,6),f=R.slice(6);
 if(!(K[0]>0&&K[1]>0&&Number.isFinite(q.x)&&Number.isFinite(q.y)))throw Error('invalid calibration');
 if([r,d,f].some(v=>Math.abs(dot(v,v)-1)>1e-4)||Math.abs(dot(r,d))>1e-4||Math.abs(dot(d,f))>1e-4||Math.abs(dot(r,f))>1e-4||dot(cross(r,d),f)<.9999)throw Error('expected world-to-camera SO(3)');
 return {R,T,K}
}
function pixelRay(q,registry,reference=false){
 const c=cameraOf(q,registry,reference),x='origin'in q?0:q.x,y='origin'in q?0:q.y;
 if('origin'in q&&('view'in q||'R'in q))throw Error('ambiguous ray input');
 const frame=Float64Array.from([...c.R,...c.T,...c.K,x,y]);
 const origin=[],direction=[],u=(x+.5-c.K[2])/c.K[0],v=(y+.5-c.K[3])/c.K[1];
 for(let i=0;i<3;i++){
   origin.push(-(c.R[i]*c.T[0]+c.R[3+i]*c.T[1]+c.R[6+i]*c.T[2]));
   direction.push(c.R[i]*u+c.R[3+i]*v+c.R[6+i])
 }
 return {frame,origin,direction:unit(direction),camera:c,x,y}
}
module.exports={pixelRay}
