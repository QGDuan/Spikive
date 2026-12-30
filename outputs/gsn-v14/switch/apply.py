"""Move expensive loading off the UI, preserve pulse inference and scene surface ownership."""
from pathlib import Path
import sys,json
here=Path(__file__).resolve().parent
root=Path(sys.argv[1])
def add(name):return (here/name).read_text()
def replace(old,new):
    global s
    assert s.count(old)==1,(s.count(old),old)
    s=s.replace(old,new)
def insert(marker,name):replace(marker,add(name)+'\n'+marker)
def write(file):
    p=root/file; temp=p.with_suffix('.changed');temp.write_text(s);temp.replace(p)
s=(root/'decode12.js').read_text()
# Upgrade an existing patched viewer without touching any subsequent edits to
# the inference code, propagation controls or optional coverage layer.
if "if(q.type==='appearance14')" in s:
    old="separate.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data);"
    if old in s:
        new=add('worker.js').split('   separate.onmessage=',1)[1].split('   separate.onerror=',1)[0].rstrip()
        replace(old,'separate.onmessage='+new)
        write('decode12.js')
    sys.exit()
replace('function makePure11({','function makePure11({histogram14,')
replace(' let pos=0,neg=0;',' let pos=0,neg=0,threshold=0,low=0,median=0;')
replace(' for(let i=0;i<n;i++)if(valid[i]){', ''' if(histogram14){
  [threshold,low,median,pos,neg]=histogram14
 }else{
 for(let i=0;i<n;i++)if(valid[i]){''')
replace(' let advantage=0,best=-Infinity,threshold=0;', ' let advantage=0,best=-Infinity;')
replace(' let miss=0,fp=1,risk=Infinity,low=0,median=0;', ' let miss=0,fp=1,risk=Infinity;')
replace(' const syn=(a,b)=>',' }\n const syn=(a,b)=>')
insert('function posePicks(common,patch){','appearance.js')
hist=json.loads(add('histograms.json'));assert len(hist)==32
insert(" async function load(key,priority){",'worker.js')
replace(' async function load(key,priority){',' const frozen14='+json.dumps(hist,separators=(',',':'))+';\n async function load(key,priority){')
replace("  const key=tag+'@'+m.sha+'/'+s.sha;", """  const key=tag+'@'+m.sha+'/'+s.sha+'/'+manifest[pose].sha+'/'+manifest[base].sha+'/'+manifest[geo].sha;
  const cam=q.cameras?.find(c=>c.view===q.view14);
  // Only a verified compressed field in the matching order may reuse its
  // two empirical histograms. PLYs and all other inputs recompute them.
  const dict=frozen14[tag];
  const histogram14=!q.file&&self.crypto?.subtle&&dict?.field===m.sha&&dict.appearance===manifest[base].sha&&dict.adjacency===manifest[geo].sha?dict.values:null;""")
replace("  const baseTask=first?", "  if(cam&&!cached)split14();\n  const baseTask=first?")
k=s.index('  const visual=Promise.all([baseTask,patchTask])');e=s.index('  const baseGraph=first?',k)
s=s[:k]+"""  const visual=Promise.all([baseTask,patchTask]).then(async([g,patch])=>{
   const t=performance.now(),owner14=q.file?null:key;
   // A cached network and its exact display data are always evicted separately.
   // Reuse only if both independently match the incoming teacher identity.
   if(cached&&q.display14===key&&cached.center14){
    post({type:'cloud',teacher,owner14,reuse14:true});
    timing.appearance=performance.now()-t;
    return {g,patch,xyz:cached.center14}
   }
   const model=cam?await offload14(g,patch,manifest[base].sha,cam):poseModel(g,patch);
   const copy=model.xyz.slice();
   post({type:'cloud',teacher,owner14,...model},transfer14(model));
   timing.appearance=performance.now()-t;
   return {g,patch,xyz:copy};
  });
"""+s[e:]
replace('net=makePure11({n:m.n,','net=makePure11({histogram14,n:m.n,')
replace('   net.teacher=teacher;', '   net.center14=common.xyz;net.teacher=teacher;')
replace("if(q.type==='park'){previous=null;return}","if(q.type==='appearance14'){appearance14(q);return}\n   if(q.type==='park'){discard14();previous=null;return}")
write('decode12.js')

s=(root/'play12.js').read_text()
# A pending frame is also a preview, so draw that preview off-thread.
replace('function moving13(proj,key){','function moving13(proj,key,pending){')
replace(' if(!orbiting)return current?.key===key?current:null;',' if(!orbiting&&!pending)return current?.key===key?current:null;')
replace('     if(orbiting)queue()','     if(orbiting||job.pending)queue()')
replace('    if(orbiting&&next?.owner===motionOwner13()', '    if((orbiting||next?.pending)&&next?.owner===motionOwner13()')
replace('  const job={owner,key,params:', '  const job={owner,key,pending,params:')
replace('moving13({w,h,focal,dx0,dy0,size},desired):null;', 'moving13({w,h,focal,dx0,dy0,size},desired,pending):null;')
replace(" if(orbiting&&!motion&&!motionDisabled13){\n  cloud.dataset.render='moving';return"," if(quick&&!motion&&!motionDisabled13){\n  cloud.dataset.render=orbiting?'moving':'pending';return")
# Avoid transferring a tensor across the UI by copy: forward primed buffers to the renderer once.
replace('let drawer12, running12,', 'let prime14,previous14,pending14;\nlet drawer12, running12,')
replace(' const bind=bound12===identity?null:{vertices,axes,camera:camera(),model:{sh:model.sh,opacity:model.opacity}};', '''  const primed=bound12!==identity&&prime14?.serial===serial?prime14.data:null;
  const bind=bound12===identity?null:primed||{vertices,axes,camera:camera(),model:{sh:model.sh,opacity:model.opacity}};
  const transfer=primed?[bind.vertices.buffer,bind.axes.buffer,bind.model.sh.dc.buffer,bind.model.sh.books.buffer,bind.model.sh.codes.buffer,bind.model.opacity.buffer]:[];
  prime14=null;''')
replace('drawer12.postMessage({...proj,serial,seq,bind,frame,yaw,pitch,shOn,isolated,ids:isolated?result.ids:null});', 'drawer12.postMessage({...proj,serial,seq,bind,frame,yaw,pitch,shOn,isolated,ids:isolated?result.ids:null},transfer);')
replace('function setCamera(keep=false){','function setCamera(keep=false,initial=null,render=null){')
replace(' vertices=new Float32Array(3*n);axes=new Float32Array(6*n);\n buckets=new Int32Array(65536);nextDepth=new Int32Array(n);sceneSerial++;',''' buckets=new Int32Array(65536);nextDepth=new Int32Array(n);sceneSerial++;
 prime14=null;
 if(initial?.view===view()&&initial.vertices.length===3*n&&initial.axes.length===6*n){
  vertices=initial.vertices;axes=initial.axes;
  if(render)prime14={serial:sceneSerial,data:render};
  if(keep&&frame)queue();else pose();
  return
 }
 vertices=new Float32Array(3*n);axes=new Float32Array(6*n);''')
replace('function changeScene(first=false){','function changeScene(first=false){\n previous14=prime14=pending14=null;')
replace('function fail(error){','function fail(error){\n previous14=prime14=pending14=null;')
replace(' worker?.terminate();worker=thread;workerScene12=null;', ' previous14=prime14=pending14=null;\n worker?.terminate();worker=thread;workerScene12=null;')
replace('  const current=worker;', '''  const current=worker;
  const reusable=previous14?.model.teacher===t?previous14:null;''')
replace("    if(data.type==='error')throw Error(data.message);", """    // Rapid teacher changes coalesce behind an in-flight load. Discard
    // every message belonging to an abandoned owner, including its cloud.
    if(pending14?.worker===current){
     if(pending14.next){
      if(data.type==='error'){pending14=null;bind(true,queued);return}
      if(data.type==='loaded'){
       const request=pending14.next;pending14.next=null;
       current.postMessage(request)
      }
      return
     }
     if(data.type==='loaded'||data.type==='error')pending14=null
    }
    if(data.type==='error')throw Error(data.message);""")
replace('     model=data;order=new Uint32Array(model.xyz.length/3);idbuf=null;setCamera(keep);plot()', '''     if(data.teacher!==t||data.reuse14&&reusable?.model.owner14!==data.owner14)throw Error('模型缓存不匹配');
     // On desktops keep at most one previous camera transform (under 48 MiB).
     // Cache neither selections nor semantic results. Low-memory devices skip it.
     previous14=model?.owner14&&model.xyz.length/3*100<=48*1048576&&navigator.deviceMemory>=8?
      {model,initial:{view:view(),vertices,axes}}:null;
     const initial=data.reuse14?reusable.initial:data.initial14,render=data.render14;
     data.initial14=data.render14=null;
     model=data.reuse14?reusable.model:data;order=new Uint32Array(model.xyz.length/3);idbuf=null;setCamera(keep,initial,render);plot()''')
replace("  current.postMessage({type:first?'load':'teacher',scene:sc,teacher:t,manifest:BOOT.packs,cameras:catalog[sc],file:owned?.file})","""  const request={type:first?'load':'teacher',scene:sc,teacher:t,manifest:BOOT.packs,cameras:catalog[sc],file:owned?.file,view14:view(),display14:owned?null:reusable?.model.owner14};
  if(pending14?.worker===current)pending14.next=request;
  else{pending14={worker:current};current.postMessage(request)}""")
replace("$('teacher').onchange=()=>bind(!loaded||busy,queued||selected);","$('teacher').onchange=()=>bind(!worker||workerScene12!==scene()||!loaded&&pending14?.worker!==worker,queued||selected);")
write('play12.js')
