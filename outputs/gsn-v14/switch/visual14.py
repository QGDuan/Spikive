"""Select displayed pixels by accumulated premultiplied visible alpha on settled 3D frames."""
from pathlib import Path
import sys
root=Path(sys.argv[1]);here=Path(__file__).resolve().parent
def write(file,data):
 p=root/file;t=p.with_suffix('.changed');t.write_text(data);t.replace(p)
def replace(old,new):
 global s
 assert s.count(old)==1,old
 s=s.replace(old,new)
def section(start,stop,body):
 global s
 i=s.index(start);j=s.index(stop,i)
 s=s[:i]+body+s[j:]

# Specialise the existing camera/depth/footprint code, so visual coverage tracks
# precisely the same near plane, integer centres, low pass, LUT and occlusion.
w=(root/'w10splat.js').read_text()
assert 'function coverage14(' not in w
s=w[w.index('function draw({'):w.index('// Pack visible Gaussian')]
section('function draw({',' const cs=', '''function coverage14({w,h,focal,dx0,dy0,size,frame,yaw,pitch,opacity,isolated,ids,vertices,axes,camera}){
 const n=vertices.length/3,active=new Uint8Array(n);
 for(const id of ids)active[id]=1;
 const nextDepth=new Int32Array(n),buckets=new Int32Array(65536);
 const all=new Float32Array(w*h),selected=new Float32Array(w*h);
''')
replace(' const {sh,opacity}=model;','')
s=s.replace('isolated&&!source','isolated')
section(' const basis=new Float64Array',' // Stable depth','')
section('  let red=dc[j]','  if(horizon)clipCone','  const on=active[i];\n')
section('   let row=py;', '   const off=py-y0','   const row=py;\n')
replace('const loc=row*w+px,o=loc*4,w0=1-accum[o+3];','const loc=row*w+px,w0=1-all[loc];')

s=s[:s.index('    if(w0*(1-a)<.0001)')]+'''    if(w0*(1-a)<.0001){all[loc]=1;continue}
    // All Gaussians attenuate incident light, including unselected occluders.
    // Only the selected surfaces accumulate in the visible coverage channel.
    const mass=a*w0;
    all[loc]+=mass;
    if(on)selected[loc]+=mass
   }
  }
 }
 return selected
}
'''
w=w.replace('host.W10={draw};',s+'\nhost.W10={draw,coverage14};')
assert 'host.W10={draw,coverage14};'in w
s=(root/'time12draw.js').read_text()
replace('self.onmessage=async({data:job})=>{', (here/'visualThread.js').read_text()+'''
self.onmessage=async({data:job})=>{
 if(job.coverage14){dispatchMatte14(job);return}''')
thread=s
s=(root/'play12.js').read_text()
assert 'function pulse14(data){' in s
replace('function reset12(){',(here/'visualMain.js').read_text()+'''
function reset12(){
 cancelCoverage14(true);''')
replace('function fail12(error){','function fail12(error){\n cancelCoverage14(true);')
replace('   if(thread!==drawer12 || data.seq!==running12?.seq)return;', '''   if(data.coverage14){if(thread===drawer12)acceptCoverage14(data);return}
   if(thread!==drawer12 || data.seq!==running12?.seq)return;''')
replace('function move(){','function move(){\n cancelCoverage14();')
replace('function setResult(data){','function setResult(data){\n cancelCoverage14();visibleCache14.clear();')
replace('function clear(){','function clear(){\n cancelCoverage14();visibleCache14.clear();')
replace("   label14(lastWave())","   label14(lastWave());queue()")
replace(' color.set(raster);',' const coverage=visibleMask14(full,key,exact,n);\n color.set(raster);')
section('  const i=k*4,active=order[id]&&order[id]<=n;', '  color[i]=raster[i]*wt', '''  const i=k*4,c=sem?colors[semanticClass]:0x40ffc0;
  // Linear colour interpolation between background dimming and the selected
  // tint. The 0.5 coverage isocontour is halfway between these exact colours.
  const f=coverage?coverage[k]:order[id]&&order[id]<=n?1:0;
  const blend=f*(isolated?.04:.58),wt=(1-f)*.46+f-blend;
''')
replace('  if(active)color[i+3]=Math.max(raster[i+3],232)', '  if(quick&&f)color[i+3]=Math.max(raster[i+3],232)')
replace("else if(complete){shot12=null;capture12()}","else if(complete&&cloud.dataset.coverage14!=='pending'){shot12=null;capture12()}")
write('w10splat.js',w)
write('time12draw.js',thread)
write('play12.js',s)
