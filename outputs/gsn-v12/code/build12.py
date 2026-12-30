from pathlib import Path
import shutil,base64,time12render
C=Path(__file__).resolve().parent
import os,optional12
out=Path(os.environ.get('RAY12',C.parent/'ray'));v=C.parents[1]/'gsn-v11/ray'
def save(name,data):
    assert 'shared.hebb' not in data
    (out/name).write_text(data)
def src(name):return (C/name).read_text()
head=(v/'decode11.js').read_text().split('/*\n * Offline co-firing')[0]
i=head.index(' const K=2048,W=')
j=head.index('\n}',i)
head=head[:i]+' return {n,order,adj,cameras,picks,topology:topology12(adj,n,order)}'+head[j:]
head+='\nconst vector12Bytes='+repr(base64.b64encode((C/'vector12.wasm').read_bytes()).decode())+';\n'
# Strip development-only alternatives from the production decoder.
pulse=src('pulse12.js')
i=pulse.index("       const mix=")
j=pulse.index("       stamp[j]=epoch",i)
pulse=pulse[:i]+"""       const score=base*base/(base*base+(1-base)*(1-base));
       cached[j]=.75*score+.25*u;
"""+pulse[j:]
pulse=pulse.replace(" if(n<1||", " if(style!=='odds')throw Error('unsupported synapse configuration');\n if(n<1||")
save('decode12.js',head+src('vector12.js')+src('time12.js').split('if (typeof module')[0]+pulse+src('frontend12.js'))
for f in ('cache12.js','time12draw.js'):shutil.copyfile(C/f,out/f)
s=time12render.patch((v/'play11.js').read_text())
def sub(o,n):
    global s
    assert s.count(o)==1,o
    s=s.replace(o,n)
def line(o,n):
    row,=[r for r in s.splitlines() if o in r]
    sub(row,n)
sub('decode11.js','decode12.js')
sub('gsn.3d.clicks.11g','gsn.3d.clicks.12')
sub('GSN11/','GSN12/');sub('GSN  10','GSN  12')
sub("gate:data.learned?'attention3':'local',","gate:'self12',events:data.events,synapseSha:BOOT.packs[scene()+'-'+teacher()+'-syn'].sha,")
line("const choices={confirm:", """const choices={confirm:['球谐脉冲','每个模型用自己的冻结特征学习突触和时间门。点击激活种子，邻居按方向接收脉冲。没有新激活时，传播结束。']};""")
line("$('policyDetail').textContent=", """ $('policyDetail').textContent='每个高斯沿 12 个近邻、补充的反向边与组内远端边传播。一阶球谐核按方向调制局部输入。当前输入不足时，神经元可利用逐拍衰减的记忆。即使输入饱和也无法越过阈值时，停止接收。';""")
line("$('trace').textContent=data.synapse?", """ $('trace').textContent=data.events?'同拍 '+format(data.events.same)+' · 跨拍 '+format(data.events.cross)+' · 停止 '+format(data.events.stop):'';
 if(data.events)$('shActual').textContent='一阶方向核 · 记忆衰减 ρ = '+data.events.decay.toFixed(3);""")
sub("mlpBytes=data.head;gate11=data.policy;", """mlpBytes=data.head;gate11=data.policy;
     cloud.dataset.loading=JSON.stringify({...data.timing,hit:data.cached,engine:data.engine});
     $('shActual').textContent='一阶方向核 · 记忆衰减 ρ = '+gate11.rho.toFixed(3);""")
sub("function changeScene(first=false){", """// At most one additional scene on a desktop. Keep the exact scene-specific
// graph in its own worker, and discard it after an idle minute.
let dormant12,workerScene12,resumed12;
function changeScene(first=false){""")
sub(" worker?.terminate();worker=null;\n model=photo", """ const next=!matchingFile&&dormant12?.scene===sc?dormant12.worker:null;
 if(next){clearTimeout(dormant12.timer);dormant12=null}
 if(worker&&loaded&&!busy&&workerScene12&&cloudKind==='rvq'&&navigator.deviceMemory>=8&&!online){
  if(dormant12){clearTimeout(dormant12.timer);dormant12.worker.terminate()}
  worker.onmessage=worker.onerror=null;
  worker.postMessage({type:'park'});
  dormant12={worker,scene:workerScene12,timer:setTimeout(()=>{dormant12?.worker.terminate();dormant12=null},60000)}
 }else worker?.terminate();
 worker=null;resumed12=next;
 model=photo""")
sub("worker=new Worker('decode12.js')", """worker=resumed12||new Worker('decode12.js');if(resumed12)first=false;resumed12=null;workerScene12=sc""")
sub("worker?.terminate();worker=thread;", """worker?.terminate();worker=thread;workerScene12=null;""")
save('play12.js',s)
s=(v/'index.html').read_text()
s=s.replace('boot11.js','boot12.js').replace('play11.js','play12.js').replace('w10cache.js','cache12.js')
line('离线用上一版',"""  <p>八个场景、四个模型，各自从冻结特征学习连接。每次点选重新传播。同拍表示当前输入已足够，跨拍表示激活时用到了先前的输入，停止只统计饱和后仍无法激活的点。等待到传播结束和特征缺失的点另计。传播速度不含下载与绘制。视口的 SH 3 控制随视角变化的颜色。</p>""")
sub('对齐教师为 C-RADIOv4-H，类别由当前点云预测。','语言空间由 C-RADIOv4-H 对齐，只作事后类别预测，不参与实例传播。')
save('index.html',s)
save('studio9.css',(v/'studio9.css').read_text()+'\n#trace{white-space:normal;overflow-wrap:anywhere;line-height:1.5}\n')
optional12.add(out)
print('bytes',sum(f.stat().st_size for f in out.rglob('*')if f.is_file()))
