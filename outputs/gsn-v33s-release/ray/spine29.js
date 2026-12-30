'use strict';
// Interactive, data-driven illustration of the directional synapses. Inspired
// by Spikive-synapse-zh.png. No fitted appearance model or precomputed sample.
// The small and enlarged views are the same 3D field. Sphere sweeps with a
// per-pixel depth buffer keep the soma and each tapered process joined while
// allowing a terminal to pass behind another branch during a rotation.
const Spine28=(()=>{
 const $=id=>document.getElementById(id),small=$('cell28'),large=$('neuron28');
 const sat=x=>Math.min(1,Math.max(0,x)),smooth=x=>sat(x)**2*(3-2*sat(x)),lerp=(a,b,t)=>a+(b-a)*t;
 const mix=(a,b,t)=>a.map((v,j)=>lerp(v,b[j],t));
 const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 const unit=u=>{const n=Math.hypot(...u)||1;return u.map(t=>t/n)};
 const core=[47,146,180],weak=[54,95,170],strong=[24,213,174];
 const tips=[[251,118,83],[40,232,179],[219,240,255]];
 // Exact expansion of the two spherical polynomials. Their ratio is the
 // normalized conduction field. Lower orders are an inspection aid only.
 function prepare(f,degree=3){
  const coeff=kernelSH14(f.kernel),count=(degree+1)**2;
  const response=d=>{
   if(!d.some(Boolean))return f.strengths.reduce((a,b)=>a+b,0)/(f.strengths.length||1);
   const y=Y10(...d);let n=0,z=0;
   for(let j=0;j<count;j++){n+=coeff[0][j]*y[j];z+=coeff[1][j]*y[j]}
   return z>1e-8?sat(n/z):0
  };
  const directions=f.axes.map(unit);
  const arms=directions.map((d,i)=>{
   const a=response(d),base=[0,0,0];
   // Nearby directions share the visible base of the branch. Its terminal
   // still ends exactly on the measured ray. Length and curvature are
   // illustrative, never used to select IDs or modify the synaptic kernel.
   for(const v of directions){
    const z=Math.exp((dot(v,d)-1)*8);
    for(let k=0;k<3;k++)base[k]+=z*v[k]
   }
   const trunk=unit(base),on=f.seeds[i]?2:f.active[i],w=sat(f.weights[i]);
   const tip=tips[on],flux=sat(f.effective?.[i]??w);
   const steps=116,line=[];
   const end=.83+.074*Math.sin(i*2.39996+.7);
   for(let j=0;j<=steps;j++){
    const t=j/steps,v=mix(trunk,d,smooth((t-.18)/.77));
    for(let k=0;k<3;k++)v[k]+=.051*Math.sin(Math.PI*t)*Math.sin(8*t+i*5.61+k*3.8);
    const u=unit(v),alpha=response(u),stem=lerp(.11,end,t);
    const swell=smooth((t-.84)/.16);
    const width=(.009+.016*alpha)*(1+.045*Math.sin(17*t+i))+.075*Math.exp(-6.5*t)+(.018+.009*w)*swell;
    const shade=mix(core,mix(weak,strong,alpha),smooth((t-.015)/.42));
    const c=mix(shade,tip,smooth((t-.79)/.14));
    line.push({x:stem*u[0],y:stem*u[1],z:stem*u[2],r:width,c,t})
   }
   line.at(-1).r=.024+.023*Math.sqrt(w);
   return {i,d,line,a,w,flux,tip,on,colocated:!d.some(Boolean),target:f.targets[i],strength:f.strengths[i]}
  });
  return {coeff,arms,degree,fan:f}
 }
 function viewPose(arms){
  let best=-1,pose=[.48,-.32];
  // A single camera criterion for all scenes: prefer visible thin branches.
  for(let i=0;i<24;i++){
   const yaw=2.399963*i,pitch=Math.asin((i+.5)/12-1)*.85;
   const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
   const pts=arms.map(({d:[x,y,z]})=>[cy*x+sy*z,cp*y-sp*(-sy*x+cy*z)]);
   let score=0;
   for(let j=0;j<pts.length;j++){
    const [x,y]=pts[j];let gap=1;
    for(let k=0;k<pts.length;k++)if(k!==j)gap=Math.min(gap,Math.hypot(pts[k][0]-x,pts[k][1]-y));
    score+=Math.min(.8,Math.hypot(x,y))+Math.min(.32,gap)
   }
   if(score>best){best=score;pose=[yaw,pitch]}
  }
  return pose
 }
 function raster(canvas,mini){
  const ctx=canvas.getContext('2d');
  let zbuf,image,pixels,bg=[],rows=[];
  return function draw(obj,az,tilt,zoom,marks,focus,phase=-10){
   const box=canvas.getBoundingClientRect();
   if(!box.width||!box.height)return [];
   const density=mini?Math.min(2.2,475/box.height):Math.min(2,920/box.height);
   const w=Math.ceil(box.width*density),h=Math.ceil(box.height*density);
   if(!image||canvas.width!==w||canvas.height!==h){
    canvas.width=w;canvas.height=h;
    image=ctx.createImageData(w,h);pixels=image.data;zbuf=new Float32Array(w*h);
    bg=Array.from({length:h},()=>[w,-1])
   }
   for(let k=0;k<h;k++){bg[k][0]=w;bg[k][1]=-1}
   zbuf.fill(-1e5);pixels.fill(0);
   const r=.48*zoom*Math.min(w,h),cy=Math.cos(az),sy=Math.sin(az),cp=Math.cos(tilt),sp=Math.sin(tilt);
   const project=({x,y,z})=>{
    const a=cy*x+sy*z,b=-sy*x+cy*z;
    return [w/2+r*a,h/2-r*(cp*y-sp*b),r*(sp*y+cp*b)]
   };
   // A short smooth maximum removes seams at attachments but leaves
   // separated front/back faces intact. The depth gradient shades the union.
   function add(x,y,z,radius,c){
    const R=Math.max(1,radius),rr=R*R,blend=Math.max(.56,R*.17);
    for(let j=Math.max(0,Math.ceil(y-R));j<=Math.min(h-1,y+R);j++){
     const d=rr-(j-y)*(j-y),dx=Math.sqrt(Math.max(0,d));
     const l=Math.max(0,Math.ceil(x-dx)),u=Math.min(w-1,Math.floor(x+dx));
     const b=bg[j];if(l<b[0])b[0]=l;if(u>b[1])b[1]=u;
     for(let i=l,p=j*w+l;i<=u;i++,p++){
      const q=z+Math.sqrt(Math.max(0,d-(i-x)*(i-x))),prev=zbuf[p],delta=q-prev;
      if(delta<=-blend)continue;
      const k=p<<2;
      if(delta>=blend){
       zbuf[p]=q;pixels[k]=c[0];pixels[k+1]=c[1];pixels[k+2]=c[2]
      }else{
       const a=.5+.5*delta/blend;
       zbuf[p]=prev+a*delta+a*(1-a)*blend;
       for(let t=0;t<3;t++)pixels[k+t]+=(c[t]-pixels[k+t])*a
      }
      pixels[k+3]=255
     }
    }
   }
   add(w/2,h/2,0,.188*r,core);
   rows=[];
   for(const arm of obj.arms){
    if(arm.colocated)continue;
    const hit=focus===arm.i;
    let tip;
    for(const v of arm.line){
     const p=project(v);
     const blink=phase>-.1&&phase<1.1?Math.exp(-((v.t-phase)**2)/.0035)*Math.sqrt(arm.flux):0;
     const c=blink>.01?mix(v.c,[255,236,127],blink):hit?mix(v.c,[224,255,249],.28):v.c;
     add(p[0],p[1],p[2],v.r*r*(1+.3*blink+(hit?.14:0)),c);
     tip=p
    }
    rows.push({i:arm.i,x:tip[0],y:tip[1],z:tip[2],w:arm.w,t:arm.tip,on:arm.on})
   }
   for(let j=0;j<h;j++){
    const b=bg[j];
    for(let i=b[0],p=j*w+b[0];i<=b[1];i++,p++){
     const z=zbuf[p];if(z<-9e4)continue;
     const left=i>0?zbuf[p-1]:z,right=i<w-1?zbuf[p+1]:z,up=j>0?zbuf[p-w]:z,down=j<h-1?zbuf[p+w]:z;
     const a=z-left,bx=right-z,c=z-up,by=down-z;
     const nx=Math.abs(a-bx)<2.2?-(a+bx)*.5:-((Math.abs(a)<Math.abs(bx))?a:bx);
     const ny=Math.abs(c-by)<2.2?-(c+by)*.5:-((Math.abs(c)<Math.abs(by))?c:by);
     const inv=1/Math.sqrt(nx*nx+ny*ny+1);
     const d=Math.max(0,(-.43*nx-.68*ny+.59)*inv),s=Math.max(0,(-.237*nx-.38*ny+.894)*inv);
     const spec=72*s**32+17*s**7,rim=(1-inv)**3;
     const gain=.58+.55*d+.31*rim,k=p<<2;
     pixels[k]=pixels[k]*gain+spec+11*rim;
     pixels[k+1]=pixels[k+1]*gain+spec+31*rim;
     pixels[k+2]=pixels[k+2]*gain+spec+42*rim
    }
   }
   ctx.putImageData(image,0,0);
   if(marks||focus>=0){
    const marked=[],q=12*density;
    ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.font='bold '+(q*.98)+'px ui-monospace,monospace';
    const picks=[...rows].sort((a,b)=>(b.i===focus)-(a.i===focus)||b.z-a.z);
    for(const t of picks){
     const pinned=t.i===focus;if(!pinned&&(!marks||marked.length>=5))continue;
     const u=t.x-w/2,v=t.y-h/2,n=Math.hypot(u,v)||1;
     const x=Math.min(w-q-1,Math.max(q+1,t.x+u*2.45*q/n)),y=Math.min(h-q-1,Math.max(q+1,t.y+v*2.45*q/n));
     if(!pinned&&(n<q*3.5||marked.some(([a,b])=>Math.hypot(x-a,y-b)<2.25*q)||rows.some(s=>s!==t&&Math.hypot(s.x-x,s.y-y)<2*q)))continue;
     const color='rgb('+t.t.join(',')+')';
     ctx.strokeStyle=color;ctx.lineWidth=density*(pinned?1.7:1.0);
     ctx.globalAlpha=pinned?1:.85;
     ctx.beginPath();ctx.moveTo(t.x,t.y);ctx.lineTo(x,y);ctx.stroke();
     if(pinned){ctx.beginPath();ctx.arc(t.x,t.y,q*.99,0,2*Math.PI);ctx.stroke()}
     ctx.beginPath();ctx.arc(x,y,q*.94,0,2*Math.PI);ctx.fillStyle='#091820';ctx.fill();ctx.stroke();
     ctx.fillStyle=color;ctx.fillText(t.i+1,x,y+.6*density);
     marked.push([x,y])
    }
    ctx.globalAlpha=1
   }
   return rows.map(t=>({...t,x:t.x/density,y:t.y/density}))
  }
 }
 const tinyDraw=raster(small,true),fullDraw=raster(large,false);
 let cell,full,az=.5,pitch=-.2,drag,start,scheduled=0,prev=0,active=-1,bigRows=[],args;
 const reduced=()=>matchMedia('(prefers-reduced-motion: reduce)').matches;
 function mini(now){
  scheduled=0;
  if(!cell||$('spine28').hidden)return;
  const motion=start>0&&(now-start)<1150&&!drag&&!$('orb14').open&&!document.hidden;
  if(motion)scheduled=requestAnimationFrame(mini);
  if(motion&&now-prev<44)return;
  prev=now;
  tinyDraw(cell,az,pitch,1,false,-1,motion?1.25*(now-start)/1150-.1:-10)
 }
 function queue(){if(!scheduled&&cell)scheduled=requestAnimationFrame(mini)}
 small.onpointerdown=e=>{drag=[e.clientX,e.clientY];start=0;small.setPointerCapture(e.pointerId)};
 small.onpointermove=e=>{
  if(!drag)return;
  az+=(e.clientX-drag[0])*.014;pitch+=(e.clientY-drag[1])*.014;drag=[e.clientX,e.clientY];queue()
 };
 small.onpointerup=small.onlostpointercapture=small.onpointercancel=()=>drag=null;
 if(window.ResizeObserver)new ResizeObserver(queue).observe(small);
 function preview(f){
  $('spine28').hidden=!f;cell=null;start=0;
  if(!f)return;
  const n=f.active.reduce((a,b)=>a+b,0);
  $('shInfo').textContent='首拍激活 '+n+' / '+f.axes.length;
  $('origin28').textContent='三阶方向核 · #'+f.origin;
  $('links28').textContent=f.axes.length+' 个核方向 · '+f.total_out+' 条实际出边'+(f.mode==='W14'?' · 非零 '+f.enabled+' 条':f.mode==='Short'?' · 近邻转发':f.extra_out>0?' · 跨距 '+f.extra_out+' 条':'');
  cell=prepare(f);
  [az,pitch]=viewPose(cell.arms);
  if(!reduced())start=performance.now();
  queue()
 }
 function detail(f,order){
  active=-1;full=prepare(f,order);
  const nodes=full.arms.map(arm=>{
   const button=document.createElement('button');
   button.type='button';button.dataset.state=String(arm.on);
   button.setAttribute('aria-label','末梢 '+(arm.i+1)+'，邻点 '+arm.target);
   for(const v of [arm.i+1+(arm.colocated?'*':''),arm.a.toFixed(3),arm.w.toFixed(3)]){
    const span=document.createElement('span');span.textContent=v;button.append(span)
   }
   button.style.setProperty('--gain',(100*arm.w).toFixed(1)+'%');
   button.onpointerenter=button.onfocus=button.onclick=()=>focus(arm.i);
   return button
  });
  $('edgeList28').replaceChildren(...nodes);
  $('inspected28').textContent='指向末梢，查看该方向的实际传导率。';
  return full.coeff
 }
 function draw(...state){
  if(!full)return;args=state;
  bigRows=fullDraw(full,...args,active)
 }
 function focus(i){
  if(!full||active===i)return;
  active=i;
  for(const [j,b] of Array.from($('edgeList28').children).entries())b.setAttribute('aria-pressed',String(j===i));
  const arm=full.arms[i];
  if(arm)$('inspected28').textContent='邻点 #'+arm.target+(arm.colocated?' · 同址':'')+' · '+['首拍未激活','首拍激活','正点'][arm.on]+'　传导率 '+arm.strength.toFixed(3)+(full.fan.mode==='W14'?' · 电流系数 ':' · 门后 ')+arm.flux.toFixed(3);
  if(args&&!$('detail28').hidden)draw(...args)
 }
 function release(){full=null;args=null;active=-1;bigRows=[]}
 function highlight(e){
  if(!bigRows.length||e.buttons)return;
  const box=large.getBoundingClientRect(),x=e.clientX-box.left,y=e.clientY-box.top;
  let gap=19,k=-1;
  for(const r of bigRows){
   const d=Math.hypot(x-r.x,y-r.y);if(d<gap){gap=d;k=r.i}
  }
  if(k>=0)focus(k)
 }
 large.addEventListener('pointermove',highlight);
 large.addEventListener('pointerup',highlight);
 return {preview,detail,draw,release,pose:()=>full?viewPose(full.arms):[az,pitch],prepare}
})();
