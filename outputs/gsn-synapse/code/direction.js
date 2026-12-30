'use strict';
function decodeHalf(h){
 const sign=(h&32768)?-1:1,e=(h>>10)&31,m=h&1023;
 return sign*(e?(1+m/1024)*2**(e-15):m*2**-24)
}
async function attachField(d,signal){
 if(d.field||!fields[d.name]||d.custom)return;
 const info=fields[d.name];
 const pieces=await Promise.all(info.parts.map(async path=>(await packageFetch(path,{signal})).arrayBuffer()));
 const buf=await new Response(new Blob(pieces).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();
 if(info.n!==d.N||buf.byteLength!==77*d.N||GSNImport.crc32(new Uint8Array(buf))!==info.crc)throw Error('球谐参数与高斯编号不匹配');
 d.field={radius:new Float32Array(buf,0,d.N),coef:new Uint16Array(buf,4*d.N,36*d.N),trust:new Uint8Array(buf,76*d.N,d.N)}
}
function responseSH(w,offset,x,y,z){
 return .28209479177387814*w[offset]+.4886025119029199*(-y*w[offset+1]+z*w[offset+2]-x*w[offset+3])
  +1.0925484305920792*(x*y*w[offset+4]-y*z*w[offset+5]-x*z*w[offset+7])+.31539156525252005*(2*z*z-x*x-y*y)*w[offset+6]+.5462742152960396*(x*x-y*y)*w[offset+8]
}
function sourceField(d,s){
 return {w:Float32Array.from(d.field.coef.subarray(36*s,36*s+36),decodeHalf),r:d.field.radius[s],trust:d.field.trust[s]/255}
}
function queryField(d,s,mode){
 const start=performance.now(),{w,r,trust}=sourceField(d,s);
 if(mode==='shCheck'&&trust<.7){
   const ans=d.query(s,'pulse');
   return {...ans,mode,via:'local',dt:performance.now()-start}
 }
 const xyz=d.xyz,ox=xyz[3*s],oy=xyz[3*s+1],oz=xyz[3*s+2],sel=d.seen,ids=d.queue;let n=0;
 sel.fill(0);ids[n++]=s;sel[s]=1;
 const maxR=2.25*r*r;
 for(let i=0;i<d.N;i++){
   if(i===s)continue;
   const x=xyz[3*i]-ox,y=xyz[3*i+1]-oy,z=xyz[3*i+2]-oz,dist=x*x+y*y+z*z;
   if(dist>maxR)continue;
   const t=Math.sqrt(dist),off=t<=.35*r?0:t<=.7*r?9:t<=r*(1+2e-7)?18:27,inv=1/Math.max(1e-12,t);
   if(responseSH(w,off,x*inv,y*inv,z*inv)>=.5){ids[n++]=i;sel[i]=1}
 }
 return {mode,seed:s,ids:ids.slice(0,n),sel:sel.slice(),ends:[n],via:'sh',reads:0,dt:performance.now()-start}
}
let fieldYaw=.48,fieldPitch=-.2,radialBand=1,focusField=null;
const shells=['0 – 0.35 ρ','0.35 – 0.70 ρ','0.70 – 1.00 ρ','1.00 – 1.50 ρ'];
function colorRamp(t){
 const f=Math.max(0,Math.min(1,t)),v=f<.5?f*2:(f-.5)*2;
 const c=f<.5?[13,49,88]:[83,187,173],e=f<.5?[83,187,173]:[255,174,73];
 return [0,1,2].map(j=>Math.round((1-v)*c[j]+v*e[j]))
}
function drawField(){
 if(!focusField||$('bodySH').hidden)return;
 const g=$('lobe').getContext('2d'),w=g.canvas.width,h=g.canvas.height,cx=w/2,cy=h/2,R=143;
 g.clearRect(0,0,w,h);
 const frame=g.createImageData(w,h),a=frame.data;
 const cc=Math.cos(fieldYaw),sc=Math.sin(fieldYaw),cp=Math.cos(fieldPitch),sp=Math.sin(fieldPitch);
 const pal=Array.from({length:256},(_,j)=>colorRamp(j/255));
 const inside=new Uint8Array(w*h),mask=new Uint8Array(w*h);
 for(let j=0;j<h;j++)for(let i=0;i<w;i++){
   let x=(i-cx)/R,y=(cy-j)/R,z2=1-x*x-y*y;if(z2<0)continue;
   const z=Math.sqrt(z2),yp=cp*y+sp*z,zp=cp*z-sp*y;
   const X=cc*x+sc*zp,Y=yp,Z=cc*zp-sc*x;
   const f=responseSH(focusField.w,radialBand*9,X,Y,Z),p=j*w+i;
   const rgb=pal[Math.min(255,Math.max(0,Math.round(f*255)))];
   let value=(.7+.3*z)*(1+.11*(y-x));
   const phi=Math.atan2(X,Z),theta=Math.asin(Math.max(-1,Math.min(1,Y)));
   if(Math.abs(Math.sin(phi*6))<.027||Math.abs(Math.sin(theta*6))<.033)value+=.13;
   for(let k=0;k<3;k++)a[4*p+k]=rgb[k]*value;
   a[4*p+3]=255;inside[p]=1;mask[p]=+(f>=.5)
 }
 for(let p=w;p<mask.length-w;p++)if(inside[p]){
   const line=[-1,1,-w,w].some(delta=>!inside[p+delta]||mask[p]!==mask[p+delta]);
   if(line)for(let k=0;k<3;k++)a[p*4+k]=242
 }
 g.putImageData(frame,0,0);
 g.font='600 20px sans-serif';g.textAlign='center';g.textBaseline='middle';
 for(const [i,x,y,z] of [['X',1,0,0],['Y',0,1,0],['Z',0,0,1]]){
  let dx=x*cc-z*sc,zz=sc*x+z*cc,dy=cp*y-sp*zz,dz=sp*y+cp*zz;
  if(dz<-.06)continue;
  const px=cx+dx*R*1.1,py=cy-dy*R*1.1;
  g.beginPath();g.arc(px,py,14,0,Math.PI*2);g.fillStyle='#020e1bb0';g.fill();
  g.fillStyle='#e3f3fa';g.fillText(i,px,py)
 }
 $('shellValue').textContent='距离 '+shells[radialBand];
 for(const [j,b] of [...$('bandButtons').children].entries())b.classList.toggle('active',j===radialBand)
}
function updateField(d,ans){
 const show=d?.field&&ans&&ans.mode.startsWith('sh');$('synapse').hidden=!show;
 if(!show){focusField=null;return}
 focusField=sourceField(d,ans.seed);
 let fall=ans.via==='local',label=fall?'局部同拍':'球谐突触';
 $('readoutSH').innerHTML='<b>'+label+'</b> · 拟合 '+(focusField.trust*100).toFixed(1)+'%';
 $('help').textContent=fall?'球谐对训练候选的拟合分数低于 0.70，本次采用同拍脉冲。方向球仍显示该高斯学到的响应。':'四个距离层，每层 9 个实球谐系数。仅按方向和距离读取，无需查询训练视角表。拟合分数与标注 IoU 是不同指标。';
 drawField()
}
function setupField(){
 const c=$('lobe');let drag=null;
 for(let j=0;j<4;j++){const b=document.createElement('button');b.textContent=['近','中近','中远','远'][j];b.onclick=()=>{radialBand=j;drawField()};$('bandButtons').append(b)}
 c.onpointerdown=e=>{e.stopPropagation();drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};
 c.onpointermove=e=>{if(!drag)return;fieldYaw-=(e.clientX-drag[0])*.016;fieldPitch=Math.max(-1.52,Math.min(1.52,fieldPitch+(e.clientY-drag[1])*.016));drag=[e.clientX,e.clientY];drawField()};
 c.onpointerup=c.onpointercancel=c.onlostpointercapture=()=>{drag=null};
 $('collapse').onclick=()=>{const panel=$('bodySH');panel.hidden=!panel.hidden;$('collapse').textContent=panel.hidden?'+':'−';drawField()};
 if(matchMedia('(max-width:760px)').matches)$('collapse').click()
}
document.addEventListener('DOMContentLoaded',setupField);
