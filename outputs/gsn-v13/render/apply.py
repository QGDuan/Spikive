"""Apply the renderer to a V12-compatible local release directory. No model inputs are modified."""
from pathlib import Path
import sys
folder=Path(__file__).resolve().parent
def read(name): return (folder/name).read_text()
def replace(s,old,new):
    if s.count(old)!=1:raise ValueError('Unexpected source near '+old[:65])
    return s.replace(old,new)
def augment(s):
 def sub(old,new):
    nonlocal s
    s=replace(s,old,new)
 sub('const scratch=new WeakMap();',read('horizon.js')+'\nconst scratch=new WeakMap();')
 sub('const basis=new Float64Array(15),','const cone=new Float64Array(9),extents=new Float64Array(2);\n const basis=new Float64Array(15),')
 sub('  for(let py=top;py<=bot;py++){','  if(horizon)clipCone(cone,u0,v0,p,q,depth,near,tmax,w,h,dx,dy,u1,v1);\n  for(let py=top;py<=bot;py++){')
 sub('   if(horizon){lo=0;hi=w-1}', '''   if(horizon){
    clipRow(cone,w,dx,u1*delta,v1*delta,p,q,extents);
    lo=extents[0];hi=extents[1]
   }''')
 sub('raster,camera})','raster,camera,P=1,lane=0,source=null})')
 sub('const len=isolated?ids.length','const len=isolated&&!source?ids.length')
 sub('const i=isolated?ids[k]:k','const i=isolated&&!source?ids[k]:k')
 sub('  for(let py=top;py<=bot;py++){',"""  for(let py=top;py<=bot;py++){
   let row=py;
   if(P>1){
    const block=py>>5,offset=block%P;
    if(offset!==lane){
     py=((block+(lane+P-offset)%P)<<5)-1;
     continue
    }
    row=((block/P|0)<<5)+(py&31)
   }""")
 sub('const loc=py*w+px','const loc=row*w+px')
 sub('idbuf[loc]=i}','idbuf[loc]=source?source[i]:i}')
 sub('host.W10={draw};',read('bands.js')+'\nhost.W10={draw};')
 return s

def decode(s):
 s=replace(s,'function decodeModel(g){',read('tables.js')+'\nfunction decodeModel(g){')
 s=replace(s,'const levels=shcodes.length/n,books=',"""const r13=Float64Array.from({length:256},(_,i)=>Math.exp(range[0]+i*range[1]));
 const q13=Float64Array.from({length:256},(_,i)=>Math.exp(-i*range[2]));
 const levels=shcodes.length/n,books=""")
 a=s.index('  const az=shape[3*n+j]');b=s.index('  tangent[k]=',a)
 s=s[:a]+'''  const az=shape[3*n+j],theta=shape[4*n+j],turn=shape[5*n+j];
  const r=r13[shape[j]],q=r*q13[shape[n+j]];
  const cp=angle13.azc[az],sp=angle13.azs[az],ct=angle13.thc[theta],st=angle13.ths[theta],c=angle13.rzc[turn],s=angle13.rzs[turn];
'''+s[b:]
 return s

def worker(s):
 a=s.index(' const cs=Math.cos(yaw)',s.index('function drawSplats('))
 b=s.index('\n}\nfunction plot()',a)
 body=s[a:b]
 body=replace(body,'ids=isolated?result.ids:null','ids=null')
 body=replace(body,'const stride=quick?Math.max(1,Math.ceil(len/45000)):1;','const stride=1;')
 body=replace(body,'Math.pow(stride,.33)','Math.pow(originalStride,.33)')
 body=replace(body,'idbuf[loc]=i;','idbuf[loc]=origin[i];')
 motion=replace(read('motion_worker.js'),' /* KERNEL */',body)
 return replace(read('worker.js'),'  if(job.start){','  if(job.motion){drawMotion13(job);return}\n  if(job.start){')+'\n'+motion

def play(s):
 s=replace(s,'drawer12=thread;','drawer12=thread;thread.postMessage({start:true});')
 s=replace(s,'function reset12(){',read('motion.js')+'\nfunction reset12(){\n stopMotion13();')
 s=replace(s,' if(cloud.width!==w||cloud.height!==h||!pixels){',""" const desired=quick?'fast/'+sceneSerial+'/'+key:key;
 const motion=quick?moving13({w,h,focal,dx0,dy0,size},desired):null;
 if(orbiting&&!motion&&!motionDisabled13){
  cloud.dataset.render='moving';return
 }
 if(cloud.width!==w||cloud.height!==h||!pixels){""")
 s=replace(s," const drawKey=quick?'fast/'+sceneSerial+'/'+key:key;\n if(exact){",""" const drawKey=motion?.key||desired;
 if(motion){
  raster=motion.rgba;idbuf=motion.ids
 }else if(exact){""")
 s=replace(s,'orbiting=false;queue()},140)','orbiting=false;queue()},85)')
 return s

if __name__=='__main__':
 dest=Path(sys.argv[1])
 def take(k):return (dest/k).read_text()
 s=take('play12.js')
 files={'w10splat.js':augment(take('w10splat.js')),'play12.js':play(s),'time12draw.js':worker(s),'decode12.js':decode(take('decode12.js'))}
 for k,v in files.items():(dest/k).write_text(v)
