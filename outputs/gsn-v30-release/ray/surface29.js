'use strict';
// The source of the coloured lobe is the actual field passed to W10.draw.
// No IDs are re-picked and no graph decisions are made while inspecting it.
function rgbSH14(sh,i){
 if(!sh||!sh.levels||!sh.books||i<0||3*i>=sh.dc.length)return null;
 const out=Array.from({length:3},(_,ch)=>[sh.dc[3*i+ch]/.2820947918,...new Array(15).fill(0)]);
 for(let l=0;l<sh.levels;l++){
  const off=45*(sh.codes?l*256+sh.codes[sh.levels*i+l]:i);
  for(let j=0;j<45;j++)out[(j/15)|0][1+j%15]+=sh.books[off+j]
 }
 return out
}
// Addition theorem: (1+t)^3 = 2 P0 + 3.6 P1 + 2 P2 + 0.4 P3.
// Dividing by the sampling-density field avoids amplifying dense directions.
function kernelSH14(records){
 const num=new Array(16).fill(0),den=num.slice(),bands=[2,3.6,2,.4];
 for(const [x,y,z,w] of records){
   // A second physical Gaussian at this exact location has v=0. Its
   // kernel is 1 in all directions, not the l=0 term of a unit vector.
   if(!x&&!y&&!z){num[0]+=w*Math.sqrt(4*Math.PI);den[0]+=Math.sqrt(4*Math.PI);continue}
   const ylm=Y10(x,y,z);
   for(let j=0;j<16;j++){
     const l=Math.floor(Math.sqrt(j)),t=4*Math.PI*bands[l]*ylm[j]/(2*l+1);
     num[j]+=w*t;den[j]+=t
   }
 }
 return [num,den]
}
function initSurface14({$,scene,teacher,cloud,clamp,status,current}){
 const win=$('orb14'),canvas=$('surface14'),ctx=canvas.getContext('2d'),mode=$('type14'),order=$('order14'),spin=$('spin14');
 const neuron=$('neuron28'),branches=()=>mode.value==='dendrite';
 let data,az=.45,tilt=-.42,zoom=1,drag,auto=false,schedule=0,prev=0;
 const M=80,N=44,uv=[],Y=[],faces=[];
 for(let a=0;a<=M;a++)for(let b=0;b<=N;b++){
  const lon=2*Math.PI*a/M,lat=Math.PI*(b/N-.5),r=Math.cos(lat);
  const d=[r*Math.cos(lon),Math.sin(lat),r*Math.sin(lon)];
  uv.push(d);Y.push(Y10(...d));
  if(a<M&&b<N){
    const i=a*(N+1)+b;
    faces.push([i,i+1,i+N+1],[i+N+1,i+1,i+N+2])
  }
 }
 const scale=(x,k)=>x.map(a=>a*k),sat=x=>Math.max(0,Math.min(1,x));
 let geometry,rgba,depth;
 function rebuild(){
  const rgb=mode.value==='rgb',kernel=mode.value==='kernel',branch=branches(),L=(Number(order.value)+1)**2;
  const coeff=branch?Spine28.detail(data.fan,Number(order.value)):rgb?data.rgb:kernel?kernelSH14(data.fan.kernel):[data.fan.sh];
  $('detail28').hidden=!branch;canvas.hidden=branch;
  win.classList.toggle('dendrite28',branch);
  $('orbTitle14').textContent=branch?'神经元突触':'三维球谐';
  $('toggle14').lastChild.textContent=branch?' 标号':' 出边';
  $('terms14').textContent=Array.from({length:L},(_,j)=>{
    const l=Math.floor(Math.sqrt(j));
    return 'Y('+l+','+String(j-l*l-l).padStart(2)+')   '+coeff.map(v=>v[j].toFixed(6).padStart(10)).join(' ')
  }).join('\n');
  if(branch){
   $('toggle14').hidden=false;
   $('legend14').innerHTML='<div class="key28"><span>首拍激活</span><span>首拍未激活</span><span>正点</span></div>';
   const co=data.fan.axes.some(d=>!d.some(Boolean));
   const extra=data.fan.mode==='W14'?'其中 '+data.fan.enabled+' 条有非零权重。W14 根据局部核与近邻直通规则生成量化权重，额外的反向边及组内边在出边投影里查看。':data.fan.mode==='Short'?'仅前 12 条边传递脉冲，方向核保留全部邻点。':data.fan.extra_out>0?'含 '+data.fan.extra_out+' 条跨度更大的连接。':'';
   $('hint14').textContent='图示 '+data.fan.axes.length+' 个核邻点，实际出边 '+data.fan.total_out+' 条。'+extra+(co?'星号为同址邻点，无方向，按常数核计入。':'')+'分枝粗细随响应 α 变化，末梢大小随基础权重 W 变化，长度与弯曲仅作示意。首拍激活可能来自多个正点。下方两列系数依次属于 α 的分子与分母，切换阶数只改变 α 的显示。拖动旋转，滚轮缩放。';
   queueDraw();return
  }
  const values=Y.map(y=>coeff.map(c=>{
   let s=0;for(let j=0;j<L;j++)s+=c[j]*y[j];return s
  }));
  if(kernel)for(const pair of values)pair[0]=pair[1]>1.e-8?sat(pair[0]/pair[1]):0;
  const intensity=values.map(v=>rgb?.2126*Math.max(0,v[0])+.7152*Math.max(0,v[1])+.0722*Math.max(0,v[2]):Math.abs(v[0]));
  const max=Math.max(...intensity)||1;
  // Equal radial unit across directions, with no added constant term.
  geometry=uv.map((d,i)=>{
    const v=values[i],r=intensity[i]/max;
    return {v:scale(d,r),c:rgb?v.map(t=>sat(t)*255):kernel?[52+185*r*r,112+105*r,219-125*r*r]:v[0]<0?[155,132,255]:[54,231,190]}
  });
  $('toggle14').hidden=rgb;
  $('legend14').innerHTML=rgb?'<span>表面颜色取自高斯的 RGB 球谐系数</span>':'<span style="color:#55e5c2">● 正响应</span><span style="color:#ac93fc">● 负响应</span>'+($('rays14').checked?'<span style="color:#dcfff3">● 首拍通过</span><span style="color:#ffbc4e">● 首拍未过</span>':'');
  if(kernel)$('legend14').innerHTML='<span style="color:#7bb3f8">● 弱</span><span style="color:#fbd998">● 强</span><span>局部 '+data.fan.kernel.length+' 个高斯 · 峰值 '+Math.max(...intensity).toFixed(3)+'</span>';
  else if(!rgb&&data.fan.axes)$('legend14').innerHTML='<span style="color:#55e5c2">● 正响应</span><span style="color:#ac93fc">● 负响应</span>'+($('rays14').checked?'<span style="color:#dcfff3">● 首拍激活</span><span style="color:#ffbc4e">● 首拍未激活</span>':'');
  $('hint14').textContent=(kernel?'先用 (1 + u·v)³ 对邻居的突触强度加权，再除以方向采样密度。下方两列为分子和分母，截断后显示值限于 0 到 1。近邻直通和远端边另计。':rgb?'沿相机指向高斯的方向计算视角色，半径为亮度除以采样峰值。常量项含渲染偏置，系数按 R、G、B 排列。':'半径是出边权重投影到实球谐后的绝对值，按方向采样峰值归一化。线宽表示出边权重。负值源于截断投影，不表示负脉冲。')+'  拖动旋转，滚轮缩放。阶数只改变这张图。';
  if(kernel&&data.fan.free30)$('hint14').textContent='α(u) = Σₖ sₖ (1 + u·vₖ)³ / Σₖ (1 + u·vₖ)³。sₖ 是邻点方向 vₖ 上的传导率。下方两列依次为分子和分母。截断值限于 0 到 1，阶数只改变显示。拖动旋转，滚轮缩放。';
  queueDraw()
 }
 function draw(){
  if(branches()){Spine28.draw(az,tilt,zoom,$('rays14').checked);return}
  const rect=canvas.getBoundingClientRect(),density=Math.min(devicePixelRatio,1.7,1150/Math.max(1,rect.width));
  const w=Math.max(1,Math.round(rect.width*density)),h=Math.max(1,Math.round(rect.height*density)),R=.43*Math.min(w,h)*zoom;
  if(canvas.width!==w||canvas.height!==h||!rgba){
    canvas.width=w;canvas.height=h;rgba=ctx.createImageData(w,h);depth=new Float32Array(w*h)
  }
  depth.fill(-Infinity);const px=rgba.data;px.fill(0);
  const ca=Math.cos(az),sa=Math.sin(az),cb=Math.cos(tilt),sb=Math.sin(tilt),mid=[w/2,h/2,0];
  const turn=([x,y,z])=>{
    const u=ca*x+sa*z,v=-sa*x+ca*z;
    return [w/2+R*u,h/2-R*(cb*y-sb*v),R*(sb*y+cb*v)]
  };
  const pts=geometry.map(o=>turn(o.v)),rgb=mode.value==='rgb';
  // Orthographic triangle rasterizer, visibility via per-fragment depth.
  for(const [i,j,k]of faces){
    const a=pts[i],b=pts[j],c=pts[k],ca=geometry[i].c,cb=geometry[j].c,cc=geometry[k].c;
    const ax=b[0]-a[0],ay=b[1]-a[1],az=b[2]-a[2],bx=c[0]-a[0],by=c[1]-a[1],bz=c[2]-a[2];
    const nx=ay*bz-az*by,ny=az*bx-ax*bz,nz=ax*by-ay*bx;
    if(Math.abs(nz)<1.e-7)continue;
    const inv=1/nz;
    const light=rgb?1:.45+.48*Math.max(0,Math.sign(nz)*(-.43*nx-.60*ny+.67*nz)/Math.hypot(nx,ny,nz))+.10*(1-Math.abs(nz)/Math.hypot(nx,ny,nz));
    const left=Math.max(0,Math.ceil(Math.min(a[0],b[0],c[0]))),right=Math.min(w-1,Math.floor(Math.max(a[0],b[0],c[0]))),
    top=Math.max(0,Math.ceil(Math.min(a[1],b[1],c[1]))),bottom=Math.min(h-1,Math.floor(Math.max(a[1],b[1],c[1])));
    for(let y=top;y<=bottom;y++)for(let x=left;x<=right;x++){
      const u=((x-a[0])*by-(y-a[1])*bx)*inv,v=((y-a[1])*ax-(x-a[0])*ay)*inv,t=1-u-v;
      if(u<0||v<0||t<0)continue;
      const z=a[2]+u*az+v*bz,id=y*w+x;
      if(z<depth[id])continue;
      depth[id]=z;
      const dst=id*4;
      for(let d=0;d<3;d++)px[dst+d]=light*(t*ca[d]+u*cb[d]+v*cc[d]);
      px[dst+3]=255
    }
  }
  ctx.putImageData(rgba,0,0);
  function line(a,b,color,l,alpha=1){
    ctx.globalAlpha=alpha;ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.strokeStyle=color;ctx.lineWidth=l*density;ctx.stroke();ctx.globalAlpha=1
  }
  // Axes and direction markers are overlays, rays on the far side are dimmed.
  ctx.font='bold '+Math.round(13*density)+'px monospace';ctx.textAlign='center';ctx.textBaseline='middle';
  for(let i=0;i<3;i++){
    const q=[0,0,0];q[i]=1.07;
    const p=turn(q);line(mid,p,'#d7f9ff',1,.30);ctx.fillStyle='#d7f9ff';ctx.fillText('XYZ'[i],p[0],p[1])
  }
  if(!rgb&&$('rays14').checked){
    const f=data.fan.outgoing||data.fan,marks=f.weights.map((w,i)=>({p:turn(scale(f.directions.slice(3*i,3*i+3),1.01)),w,on:f.active[i]})).filter((m,i)=>!f.free30||f.axes[i].some(Boolean)).sort((a,b)=>a.p[2]-b.p[2]);
    for(const {p,w,on}of marks){
      const c=on?'#d2fff2':'#ffbc4e',alpha=p[2]>=0?.93:.46;
      line(mid,p,c,.55+w*1.45,alpha);ctx.beginPath();ctx.arc(p[0],p[1],(2+w*3)*density,0,Math.PI*2);
      ctx.fillStyle=c;ctx.globalAlpha=alpha;ctx.fill();ctx.strokeStyle='#0a191c';ctx.lineWidth=1.2*density;ctx.stroke();ctx.globalAlpha=1
    }
  }
 }
 function frame(t){
  schedule=0;if(!win.open)return;
  if(auto){az+=.00052*Math.min(60,t-(prev||t));prev=t;queueDraw()}
  draw()
 }
 function queueDraw(){if(!schedule&&win.open)schedule=requestAnimationFrame(frame)}
 function rotate(flag){auto=flag;prev=0;spin.setAttribute('aria-pressed',String(auto));spin.textContent=auto?'暂停':'自转';queueDraw()}
 function reset(){rotate(false);[az,tilt]=branches()?Spine28.pose():[.45,-.42];zoom=1}
 function open14(){
  const {model,result,idbuf,selected}=current();
  if(!model||model.preview){status('请先等待三维场景加载完成');return}
  const fan=result?.synapse;
  let i=Lineage32.inspect(model,result,selected),center=false;
  if(i<0&&idbuf){
   center=true;
   const w=cloud.width,h=cloud.height;
   let best=Infinity;
   for(let j=0;j<idbuf.length;j++)if(idbuf[j]>=0){
    const x=(j%w)-(w>>1),y=Math.floor(j/w)-(h>>1),d=x*x+y*y;
    if(d<best){best=d;i=idbuf[j];if(!d)break}
   }
  }
  const rgb=rgbSH14(model.sh,i);
  if(!fan&&!rgb){status('请先点选含球谐系数的高斯');return}
  data={fan,rgb};mode.options[2].disabled=!fan?.kernel;mode.options[0].disabled=!fan;mode.options[1].disabled=!rgb;
  mode.options[3].hidden=mode.options[3].disabled=!fan?.axes;
  mode.value=fan?.axes?'dendrite':fan?'edges':'rgb';order.value='3';$('rays14').checked=true;
  $('orbId14').textContent=scene()+'  /  '+teacher()+'   ·   '+(center?'视口中心附近':model.lineage32?'显示表面':'点选种子')+' #'+i+(model.lineage32?'  ·  神经元 #'+model.lineage32.parent[i]:'');
  win.showModal();rebuild();reset();
  if(branches())neuron.focus({preventScroll:true})
 }
 $('inspect14').onclick=$('enlarge14').onclick=$('large28').onclick=$('cell28').ondblclick=open14;
 $('close14').onclick=()=>win.close();
 win.onclose=()=>{rotate(false);drag=null;data=geometry=rgba=depth=null;Spine28.release()};
 spin.onclick=()=>rotate(!auto);$('reset14').onclick=reset;
 mode.onchange=order.onchange=rebuild;
 $('rays14').onchange=()=>branches()?queueDraw():rebuild();
 for(const canvas of [$('surface14'),neuron]){
 canvas.onpointerdown=e=>{rotate(false);drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
 canvas.onpointermove=e=>{if(drag){az+=(e.clientX-drag[0])*.012;tilt+=(e.clientY-drag[1])*.012;drag=[e.clientX,e.clientY];queueDraw()}};
 canvas.onpointerup=canvas.onlostpointercapture=canvas.onpointercancel=()=>drag=null;
 canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-.001*e.deltaY),.45,3);queueDraw()},{passive:false});
 canvas.onkeydown=e=>{const d={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];if(d){e.preventDefault();az+=d[0]*.12;tilt+=d[1]*.12;queueDraw()}};
 }
 window.addEventListener('resize',queueDraw)
}
