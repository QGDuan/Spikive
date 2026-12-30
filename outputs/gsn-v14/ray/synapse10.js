'use strict';
// Real spherical harmonics in the same order and signs as 3DGS.
function Y10(x,y,z){
 const a=x*x,b=y*y,c=z*z;
 return [.2820947918,-.4886025119*y,.4886025119*z,-.4886025119*x,
  1.0925484306*x*y,-1.0925484306*y*z,.3153915653*(2*c-a-b),-1.0925484306*x*z,.5462742153*(a-b),
  -.5900435899*y*(3*a-b),2.8906114426*x*y*z,-.4570457995*y*(4*c-a-b),.3731763326*z*(2*c-3*(a+b)),
  -.4570457995*x*(4*c-a-b),1.4453057213*z*(a-b),-.5900435899*x*(a-3*b)]
}
function initSH10(){
 const $=id=>document.getElementById(id),el=$('lobe'),ctx=el.getContext('2d'),w=el.width,h=el.height;
 let az=.35,elv=-.26,drag,fan,patches,proj;
 const dot=(x,y)=>x.reduce((acc,v,i)=>acc+v*y[i],0);
 function rebuild(){
  const m=50,n=25,xyz=[],terms=[],coef=fan.sh.slice(0,(Number($('degree').value)+1)**2);
  for(let i=0;i<=m;i++)for(let j=0;j<=n;j++){
   const a=2*Math.PI*i/m,b=Math.PI*(j/n-.5),q=Math.cos(b),u=[q*Math.cos(a),Math.sin(b),q*Math.sin(a)];
   xyz.push(u);terms.push(dot(coef,Y10(...u)))
  }
  const vmax=Math.max(...terms.map(Math.abs))||1;
  proj=xyz.map((u,k)=>u.map(v=>v*(.24+.68*Math.abs(terms[k])/vmax)));
  patches=[];
  for(let i=0;i<m;i++)for(let j=0;j<n;j++){
   const k=i*(n+1)+j;
   patches.push({keys:[k,k+1,k+n+2,k+n+1],t:terms[k]/vmax})
  }
  $('coef').textContent=coef.map((v,i)=>'Y'+Math.floor(Math.sqrt(i))+'['+(i-Math.floor(Math.sqrt(i))**2-Math.floor(Math.sqrt(i)))+'] '+v.toFixed(4)).join('   ')
 }
 function render(){
  ctx.clearRect(0,0,w,h);
  if(!fan)return;
  const ca=Math.cos(az),sa=Math.sin(az),cb=Math.cos(elv),sb=Math.sin(elv),r=.48*Math.min(w,h);
  function rot([x,y,z]){
   const u=ca*x+sa*z,v=-sa*x+ca*z;
   return [w/2+r*u,h/2+r*(cb*y-sb*v),sb*y+cb*v]
  }
  function line(a,b,c,l){
   ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.strokeStyle=c;ctx.lineWidth=l;ctx.stroke()
  }
  for(const f of [.5,.94]){
   ctx.beginPath();ctx.arc(w/2,h/2,f*r,0,Math.PI*2);ctx.strokeStyle='#2b3b44';ctx.lineWidth=1.5;ctx.stroke()
  }
  const origin=rot([0,0,0]);
  for(let i=0;i<3;i++){
   const u=rot([+(i===0),+(i===1),+(i===2)]);line(origin,u,'#70808a',1.5);
   ctx.fillStyle='#a6b8c1';ctx.font='18px monospace';ctx.fillText('XYZ'[i],u[0]-6,u[1]>h-15?u[1]-4:u[1]+8)
  }
  const p=proj.map(rot);
  for(const q of patches)q.z=q.keys.reduce((v,i)=>v+p[i][2],0);
  patches.sort((a,b)=>a.z-b.z);
  for(const {keys,t,z} of patches){
   ctx.beginPath();for(const i of keys)ctx.lineTo(p[i][0],p[i][1]);ctx.closePath();
   ctx.fillStyle='hsla('+(t>0?167:248)+',64%,'+(32+Math.abs(t)*16+z*5)+'%,.84)';
   ctx.fill();ctx.strokeStyle='rgba(219,255,246,.23)';ctx.lineWidth=1;ctx.stroke()
  }
  for(let j=0;j<fan.weights.length;j++){
   const pt=rot(fan.directions.slice(j*3,j*3+3).map(x=>x*.91)),on=fan.active[j],color=on?'#aaffdb':'#ffb871';
   line(origin,pt,color,1+fan.weights[j]*3);
   ctx.beginPath();ctx.arc(pt[0],pt[1],3+5*fan.weights[j],0,2*Math.PI);
   ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#16252f';ctx.lineWidth=1;ctx.stroke()
  }
  ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(w/2,h/2,5,0,Math.PI*2);ctx.fill()
 }
 el.onpointerdown=e=>{drag=[e.clientX,e.clientY];el.setPointerCapture(e.pointerId)};
 el.onpointermove=e=>{if(drag){az+=(e.clientX-drag[0])*.018;elv+=(e.clientY-drag[1])*.018;drag=[e.clientX,e.clientY];render()}};
 el.onlostpointercapture=el.onpointerup=()=>{drag=null};
 $('degree').onchange=()=>{if(fan){rebuild();render()}};
 return data=>{
  fan=data?.synapse;
  $('shell').hidden=!fan;
  $('shInfo').textContent=fan?'首拍通过 '+fan.active.reduce((a,b)=>a+b,0)+' / '+fan.weights.length+' 条出边':'点选高斯查看突触方向';
  if(!fan){$('coef').textContent='';render();return}
  rebuild();render()
 }
}
