"""Inject the independent visual worker in the original studio, keeping its display and overlay rules."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORKER=r"""
// The camera on the main thread stays interactive even during the exact SH pass.
// Cache immutable RGBA and strongest hit ID together. Never cache selection tints.
const frameCache12=new Map(), limit12=(navigator.deviceMemory<=4 ? 16 : 40)*1048576;
let bytes12=0, bound12=0, seq12=0, active12=-1, picture12=-1, selection12=0;
let drawer12, running12, failed12=false, point12, shot12, fastId12, fastRGBA12;
function reset12(){
 point12=shot12=null;clicked=null;pointers.clear();clearTimeout(settleTimer);orbiting=false;
 cloud.dataset.render='empty';
 // Local files have no reusable identity outside their own lifetime.
 for(const [key,box] of frameCache12)if(key.startsWith('ply')){
  bytes12-=box.bytes;frameCache12.delete(key)
 }
 if(drawer12&&(running12||bound12<0)){drawer12.terminate();running12=drawer12=null;bound12=0}
}
function fail12(error){
 // Offline workers or very large local PLYs may exceed the browser's worker budget.
 // Preserve the original renderer for this tab on failure.
 console.warn('SH render worker unavailable',error?.message||error);
 failed12=true;drawer12?.terminate();drawer12=running12=null;bound12=0;queue()
}
function worker12(){
 if(failed12||drawer12)return;
 try{
  const thread=new Worker('time12draw.js');drawer12=thread;
  thread.onerror=e=>{if(drawer12===thread){e.preventDefault();fail12(e)}};
  thread.onmessage=({data})=>{
   if(thread!==drawer12 || data.seq!==running12?.seq)return;
   const job=running12;running12=null;
   if(data.error){fail12(data.error);return}
   if(job.epoch===epoch && job.serial===sceneSerial && active12===epoch){
    const {idbuf:ids,raster:rgba}=data;
    if(ids.length!==job.area||rgba.length!==4*job.area){fail12('unexpected frame dimensions');return}
    const bytes=ids.byteLength+rgba.byteLength;
    frameCache12.set(job.key,{ids,rgba,bytes});
    bytes12+=bytes;
    while((bytes12>limit12||frameCache12.size>10)&&frameCache12.size>1){
     const oldest=frameCache12.keys().next().value;
     bytes12-=frameCache12.get(oldest).bytes;frameCache12.delete(oldest)
    }
    cloud.dataset.drawMs=data.drawMs.toFixed(2)
   }
   // Re-evaluate the current pose. A completed older job can never paint by itself.
   queue()
  }
 }catch(e){fail12(e)}
}
function viewKey12(){
 return [epoch,scene(),teacher(),view(),shOn,isolated,isolated?selection12:0,
    pitch,yaw,zoom,panX,panY,$('size').value,cloud.clientWidth,cloud.clientHeight].join('/')
}
function projection12(area,limit){
 const dpr=Math.min(1.7,window.devicePixelRatio||1,Math.sqrt(limit/area));
 const w=Math.round(cloud.clientWidth*dpr),h=Math.round(cloud.clientHeight*dpr);
 const {K,size}=camera(),f=frame.f?frame.f*Math.min(w,h):K[0]*Math.min(w/size[0],h/size[1]);
 return {w,h,dpr,focal:f*zoom,dx0:w*(.5+panX),dy0:h*(.5+panY),size:Number($('size').value)}
}
function getFrame12(proj,key){
 const found=frameCache12.get(key);
 if(found){
  frameCache12.delete(key);frameCache12.set(key,found);
  if(cacheKey!==key)performance.mark('gsn-render-commit');
  return found
 }
 if(!running12){
  worker12();
  if(!drawer12)return null;
  const serial=sceneSerial,seq=++seq12;
  const identity=scene()==='local'?-serial:serial;
  const bind=bound12===identity?null:{vertices,axes,camera:camera(),model:{sh:model.sh,opacity:model.opacity}};
  running12={seq,epoch,serial,key,area:proj.w*proj.h};
  try{
   drawer12.postMessage({...proj,serial,seq,bind,frame,yaw,pitch,shOn,isolated,ids:isolated?result.ids:null});
   bound12=identity
  }catch(e){fail12(e)}
 }
 return null
}
"""
PLOT=r"""function plot(){
 if(!model||!vertices||!frame){cctx.clearRect(0,0,cloud.width,cloud.height);return}
 if(active12!==epoch)return;
 const area=cloud.clientWidth*cloud.clientHeight;
 if(!area)return;
 const full=projection12(area,model.preview?330000:1280000);
 const {x,y,z,d,f}=frame;
 const owner=scene()==='local'?'ply'+epoch:[scene(),teacher(),activePack()?.plySha,cloudKind].join(':');
 const key=[owner,view(),shOn,full.w,full.h,isolated?selection12:0,pitch,yaw,zoom,panX,panY,
    full.size,x,y,z,d,f,model.preview?'preview':'full'].join('/');
 const async12=!failed12&&!orbiting&&!model.preview&&!!model.sh;
 const exact=async12?getFrame12(full,key):null;
 const pending=async12&&!exact&&!failed12,quick=orbiting||pending;
 const {w,h,dpr,focal,dx0,dy0,size}=quick?projection12(area,130000):full;
 if(!w||!h)return;
 if(cloud.width!==w||cloud.height!==h||!pixels){
  cloud.width=w;cloud.height=h;pixels=cctx.createImageData(w,h);cacheKey=''
 }
 const n=count(),sem=semantic(),color=pixels.data;
 const drawKey=quick?'fast/'+sceneSerial+'/'+key:key;
 if(exact){
  raster=exact.rgba;idbuf=exact.ids
 }else if(cacheKey!==drawKey||!idbuf){
  if(!fastId12||fastId12.length!==w*h){
   accum=new Float32Array(w*h*4);fastId12=new Int32Array(w*h);
   dominant=new Float32Array(w*h);fastRGBA12=new Uint8ClampedArray(w*h*4)
  }
  raster=fastRGBA12;idbuf=fastId12;
  drawSplats(w,h,focal,dx0,dy0,size,quick)
 }
 cacheKey=drawKey;
"""
COMMIT=r"""
 cloud.dataset.render=orbiting?'moving':model.preview?'preview':pending?'pending':'full';
 const complete=!quick&&!model.preview;
 if(complete&&picture12!==epoch){picture12=epoch;performance.mark('gsn-full')}
 if(point12){
  if(point12.pose!==viewKey12()){
   point12=null;if(loaded&&!busy)ready()
  }else if(complete&&!busy){
   const p=point12;point12=null;pick12(p)
  }
 }
 if(shot12){
  if(shot12!==viewKey12())shot12=null;
  else if(complete){shot12=null;capture12()}
 }
}
"""
CLICK=r"""function click3d(e){
 if(!model||busy)return;
 clearTimeout(settleTimer);orbiting=false;
 const b=cloud.getBoundingClientRect();
 point12={u:(e.clientX-b.left)/b.width,v:(e.clientY-b.top)/b.height,pose:viewKey12()};
 queued=null;plot();
 if(point12)status('点选已记录，等待完整渲染','wait')
}
function pick12({u,v}){
 const w=cloud.width,h=cloud.height;
 const x=Math.floor(u*w),y=Math.floor(v*h);
"""
CAMERA=r"""function setCamera(keep=false){
 if(!model)return;
 active12=epoch;
 const {R,T}=camera(),{xyz,tangent}=model,n=xyz.length/3;
 vertices=new Float32Array(3*n);scale=new Float32Array(n);axes=new Float32Array(6*n);
 buckets=new Int32Array(65536);nextDepth=new Int32Array(n);sceneSerial++;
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
 if(keep&&frame)queue();else pose()
}
"""
def patch(s:str)->str:
    def sub(a,b):
        nonlocal s
        if s.count(a)!=1:raise ValueError(a)
        s=s.replace(a,b)
    def section(a,b,repl):
        nonlocal s
        p=s.index(a);e=s.index(b,p);s=s[:p]+repl+s[e:]
    section('function setCamera(', 'function fit()', WORKER+CAMERA)
    # Only an isolated point whose measured radius vanishes needs this value.
    sub('scale[ids[0]]||.01;', 'Math.fround(Math.hypot(...axes.subarray(6*ids[0],6*ids[0]+3)))||.01;')
    sub('vertices,scale,frame','vertices,frame')
    sub('scale=new Float32Array(n);','')
    q=s[s.index('function drawSplats('):s.index('function plot()')]
    sub(q,q.replace('orbiting','quick').replace('dy0,size){','dy0,size,quick){'))
    section('function plot()', ' color.set(raster);', PLOT)
    sub('if(n&&pinned!=null&&!orbiting)', 'if(n&&pinned!=null&&!quick)')
    sub('\n}\nfunction move(){', COMMIT+'function move(){')
    section('function click3d(', ' let seed=-1,dist=49;', CLICK)
    sub("decode({seed:model.preview?model.originalIds[seed]:seed})","decode({seed})")
    sub('function ready(){',"function ready(){\n if(point12){status('点选已记录，等待完整渲染','wait');return}")
    sub('function setResult(data){','function setResult(data){\n selection12++;')
    sub("function decode(point){","function decode(point){\n point12=null;")
    sub("function bind(first,query){","function bind(first,query){\n reset12();worker12();")
    sub("function useLocal(file,data,thread){","function useLocal(file,data,thread){\n reset12();")
    sub("function fail(error){","function fail(error){\n reset12();active12=-1;")
    sub("plot();performance.mark('gsn-full')","plot()")
    sub("$('snapshot').onclick=()=>{\n stop();paint();plot();","""$('snapshot').onclick=()=>{
 stop();paint();clearTimeout(settleTimer);orbiting=false;
 shot12=viewKey12();plot()
};
function capture12(){""")
    sub("toBlob(blob=>download(blob,'png'),'image/png')\n};","toBlob(blob=>download(blob,'png'),'image/png')\n}")
    return s
if __name__=='__main__':
    src=ROOT.parent/'gsn-v11/ray'
    target=Path('/dev/shm/gsn12/time12/ray')
    target.mkdir(parents=True,exist_ok=True)
    for path in src.iterdir():
        if path.name!='play11.js' and not (target/path.name).exists():
            (target/path.name).symlink_to(path)
    (target/'play11.js').write_text(patch((src/'play11.js').read_text()))
    (target/'time12draw.js').write_text((ROOT/'code/time12draw.js').read_text())
