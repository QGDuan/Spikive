"""Derive patched UI source from the sealed direct build. No changes to a W14 field or solver."""
from pathlib import Path
import subprocess,os
Q=Path(__file__).resolve().parents[1];prior=Q/'code/prior';dest=Q/'studio/ray'
def publish(name,s):
    if name.endswith('.js'):subprocess.run(['node','--check','-'],input=s,text=True,check=True)
    p=dest/name;tmp=p.with_suffix('.part');tmp.write_text(s);os.replace(tmp,p)
text=(prior/'play29.js').read_text()
def replace(a,b):
    global text
    assert text.count(a)==1,a
    text=text.replace(a,b)
def between(a,b,s):
    replace(text[text.index(a):text.index(b,text.index(a))],s)
between('const scaledCanvas32','const tier32',"""// Fixed physical viewport. Only the camera moves when adjusting the 3D distance.
function canvasZoom32(){
 const box=$('cloud-box'),home=$('home');
 box.style.removeProperty('transform');
 box.dataset.scaled='false';
 home.textContent=Number(zoom.toFixed(2))+'×';
 home.title='恢复初始相机距离和画面中心';
 home.setAttribute('aria-label',home.title)
}
""")
replace('pitch,yaw,zoom,panX,panY,cloud.clientWidth','pitch,yaw,zoom,panX,panY,frame?.x,frame?.y,frame?.z,frame?.d,frame?.f,cloud.clientWidth')
replace(' const canvas=scaledCanvas32();\n return {w,h,dpr,focal:f*(canvas?1:zoom),dx0:w*(.5+(canvas?0:panX)),dy0:h*(.5+(canvas?0:panY)),size:3,scale32}',
        ' return {w,h,dpr,focal:f,dx0:w*(.5+panX),dy0:h*(.5+panY),size:3,scale32}')
replace('fit();pitch=yaw=panX=panY=0;magnify(1)','pitch=yaw=0;homeDistance35()')
between('function magnify(z,e){','function click3d(e){',"""function homeDistance35(){
 if(!model||!vertices)return;
 finish14();fit();panX=panY=0;zoom=1;
 canvasZoom32();queue()
}
function magnify(z,e){
 if(!frame||!vertices||!model||!(z>0))return;
 const next=clamp(z,.08,24);
 if(zoom===next)return;
 const r=cloud.getBoundingClientRect();
 if(!(r.width>0&&r.height>0))return;
 const u=e?clamp((e.clientX-r.left)/r.width,0,1):.5;
 const v=e?clamp((e.clientY-r.top)/r.height,0,1):.5;
 const area=cloud.clientWidth*cloud.clientHeight;
 const cam=camera();
 if(!area||!cam)return;
 const {w,h,focal,dx0,dy0,scale32}=projection12(area,model.preview?330000:1280000);
 const fx=focal,fy=focal*cam.K[1]/cam.K[0]*scale32;
 if(!(fx>0&&fy>0))return;
 const rx=(u*w-dx0)/fx,ry=(v*h-dy0)/fy;
 const sn=Math.sin(yaw),cs=Math.cos(yaw),st=Math.sin(pitch),ct=Math.cos(pitch);
 const {x,y,z:Z,d}=frame;
 const near=isolated?1e-7:.2;
 // Only an exact, pose-matched front buffer may supply a depth. During a
 // continuous wheel gesture the last anchor plane advances with the camera.
 let depth=d;
 if(active12===epoch&&frameStamp18===viewKey12()&&cloud.dataset.render==='full'&&
    idbuf?.length===w*h&&w===cloud.width&&h===cloud.height){
  const id=idbuf[Math.min(h-1,Math.floor(v*h))*w+Math.min(w-1,Math.floor(u*w))];
  if(id>=0&&3*id+2<vertices.length){
   const k=3*id;
   const hit=-ct*sn*(vertices[k]-x)+st*(vertices[k+1]-y)+ct*cs*(vertices[k+2]-Z)+d;
   if(Number.isFinite(hit)&&hit>near)depth=hit
  }
 }
 if(!(depth>0&&Number.isFinite(depth)))return;
 // Keep the focal length and principal point constant. In camera coordinates
 // the eye moves by step*(rx,ry,1), so points at different depths have
 // different magnification, and the chosen point stays on its viewing ray.
 const rest=Math.max(Math.min(depth,near*1.02),depth*(zoom/next)),step=depth-rest;
 if(!step)return;
 const dz=depth-d,X=step*rx,Y=step*ry;
 const moved={...frame,x:x+cs*X+st*sn*Y-ct*sn*dz,
     y:y+ct*Y+st*dz,z:Z+sn*X-st*cs*Y+ct*cs*dz,d:rest};
 if(![moved.x,moved.y,moved.z,moved.d].every(Number.isFinite))return;
 move();frame=moved;
 zoom=clamp(zoom*depth/rest,.08,24);
 if(Math.abs(zoom-1)<1e-9)zoom=1;
 canvasZoom32();queue()
}
""")
replace('  if(!dense32()||isolated||zoom>1||next>1)move();\n  magnify(next)',"""  const [a,b]=pointers.values();
  magnify(next,{clientX:(a[0]+b[0])*.5,clientY:(a[1]+b[1])*.5})""")
replace('  if(!clicked?.pan||!scaledCanvas32())move();','  move();')
between('cloud.onwheel=e=>{',"""$('shRender').onclick""","""cloud.onwheel=e=>{
 e.preventDefault();
 const step=e.deltaMode===1?16:e.deltaMode===2?cloud.clientHeight:1;
 magnify(zoom*Math.exp(clamp(-e.deltaY*step*.0017,-1,1)),e)
};
const outer32=$('cloud-box').parentElement;
outer32.addEventListener('wheel',e=>{
 if(e.target===outer32){e.preventDefault();magnify(zoom*Math.exp(clamp(-e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?cloud.clientHeight:1)*.0017,-1,1)))}
},{passive:false});
$('plus').onclick=()=>magnify(zoom*1.33);$('minus').onclick=()=>magnify(zoom/1.33);
$('reset').onclick=pose;$('home').onclick=homeDistance35;
""")
replace('const screen={u,v,view:view(),frame:{...frame},pitch,yaw,zoom,panX,panY,w,h,x,y,normalizedK:',"const screen={u,v,view:view(),frame:{...frame},pitch,yaw,zoom,panX,panY,w,h,x,y,projection:'dolly35',normalizedK:")
replace('拖动旋转 · 滚轮缩放', '拖动旋转 · 滚轮沿射线推拉') if text.count('拖动旋转 · 滚轮缩放')==1 else None
assert 'scaledCanvas32'not in text
publish('play29.js',text)
s=(prior/'index.html').read_text().replace('滚轮或双指缩放','滚轮或双指推拉相机').replace('缩小三维场景','后移三维相机').replace('放大三维场景','前移三维相机')
publish('index.html',s)
publish('prompts29.js',(prior/'prompts29.js').read_text().replace('滚轮缩放','滚轮沿射线推拉').replace('滚轮或双指缩放','滚轮或双指推拉相机'))
