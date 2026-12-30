"""Build only the version/visualization shell. worker29.js and all numerical assets are independently built."""
from pathlib import Path
from hashlib import sha256
import re,subprocess
O=Path(__file__).resolve().parents[2]
old=O/'gsn-v33s-release/ray'
new=O/'gsn-v0-1-release/ray'
assert old.resolve()!=new.resolve()
def read(name):
 return (old/name).read_text()
def save(name,s):
 assert '/'not in name and name not in ('worker29.js','joint01.js')
 dest=new/name
 tmp=dest.with_suffix(dest.suffix+'.stage')
 assert not tmp.exists()
 tmp.write_text(s);tmp.replace(dest)
 if name.endswith('.js'):subprocess.run(['node','--check',dest],check=True)
 print(name,len(s))
def sub(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b,1)
def edit(a,b,v=''):
 global s
 i=s.index(a);j=s.index(b,i)
 s=s[:i]+v+s[j:]

save('plans30.js',"""'use strict';
// One family of physical rows. All three releases execute in a browser worker.
const Plans30=(()=>{
 const modes=Object.freeze({
  'v0.0':{id:'V0.0',name:'V0.0',supervised:true},
  'v0.1':{id:'V0.1',name:'V0.1',joint:true,supervised:false},
  'v0.1-m':{id:'V0.1-M',name:'V0.1-M',joint:true,supervised:true}
 });
 const key=()=>document.getElementById('teacher').value==='sam2'&&document.getElementById('scene').value!=='local'
   ?document.getElementById('decoder28').value:'v0.0';
 const now=()=>modes[key()];
 const surface=sc=>GSN29.surfaces[sc];
 function graph(sc){
   if(!now().joint)return GSN29.w14[sc];
   const p=typeof Joint01!=='undefined'&&Joint01[key()]?.[sc];
   const f=surface(sc)||BOOT.packs[sc+'-sam2'];
   if(!p||!f||p.mode!=='joint01'||p.scene!==sc||p.version!==key()||p.n!==f.n||p.sha!==p.graphSha||
       (surface(sc)&&(p.xyzSha!==f.xyzSha||p.geometrySha!==f.geometrySha))||
       !/^[a-f0-9]{64}$/.test(p.sha))throw Error(now().name+' 当前场景权重缺失或不匹配');
   return p
 }
 return {modes,key,now,surface,graph}
})();
""")

# Keep the published physical W14 records byte-identical. Drop only the trailing retired variants.
s=read('boot33.js')
assert s.startswith('window.GSN29=') and s.splitlines()[0].endswith(';')
assert s.index(',"w14":')<s.index(',"free30":')<s.index(',"variants30":')
edit(',"free30":',';\n','}')
save('boot33.js',s)

s=read('studio29.css')
s=s.replace('body[data-decoder="w14"] .legacy28{display:block}', 'body.scale28 .legacy28{display:block}').replace('body[data-decoder="w14"] .modelPath', 'body.scale28 .modelPath')
save('studio29.css',s)

s=read('spine29.js')
sub("+(f.mode==='W14'?' · 非零 '+f.enabled+' 条':f.mode==='Short'?' · 近邻转发':f.extra_out>0?' · 跨距 '+f.extra_out+' 条':'')", "+' · 非零 '+f.enabled+' 条'")
sub("+(full.fan.mode==='W14'?' · 电流系数 ':' · 门后 ')","+' · 电流系数 '")
save('spine29.js',s)
s=read('surface29.js')
edit("   const extra=data.fan.mode",'\n',"""   const extra='其中 '+data.fan.enabled+' 条有非零权重。近邻和三阶方向核决定实际输入，反向和远端连接可在出边投影中查看。';""")
save('surface29.js',s)

s=read('cachetools29.js')
edit('   for(const [items,dir]of ','\n    for(const [sc,m]',"""   const joint=typeof Joint01==='undefined'?[]:['v0.1','v0.1-m'].map(k=>[Joint01[k],'joint01/']);
   for(const [items,dir]of [[GSN29.surfaces,'data33/'],[GSN29.w14,'w14d/'],...joint,[GSN29.colors,'color29/']])""")
sub("packs.push({...m,dir});if(m.edges)packs.push({...m.edges,dir})","""if(m.shared)packs.push({...m.shared,dir});
      packs.push({...m,packed:m.packedNet??m.packed,dir});
      if(m.edges)packs.push({...m.edges,dir})""")
save('cachetools29.js',s)

s=read('dataset29.js')
edit('// The W14 runtime','const digest35',"""// Only the segmentation graph changes. Never hydrate a new field with the fixed release's arcs.
importScripts('lineage32.js');
self.module={exports:{}};
importScripts('worker29.js');delete self.module;
importScripts('cache12.js','multi29.js');
let bound;
const send=(x,t=[])=>self.postMessage(x,t);
""")
s=s.replace('W14 分块参数不完整','分块参数不完整').replace('W14 资源路径无效','资源路径无效').replace('W14 权重分块校验失败','权重分块校验失败').replace('W14 权重长度不匹配','权重长度不匹配')
sub(" const g=q.network,n=m.n;", """ const g=q.network,n=m.n;
 check(g && ['v0.0','v0.1','v0.1-m'].includes(q.decoder),'未知分割版本');
 if(q.decoder!=='v0.0'){
  const p=q.joint;
  check(p&&g.sha===p.sha&&p.mode==='joint01'&&p.version===q.decoder&&p.scene===q.scene&&p.graphSha===p.sha&&p.n===n&&p.xyzSha===m.xyzSha&&p.geometrySha===m.geometrySha,'新权重与当前重建不匹配');
  if(bound?.sha===p.sha&&bound.decoder===q.decoder)return {cached:true,...bound};
  bound=null;
  const {xyz,adj,codes,W,f,weights,read14,beta01}=await loadJoint01(p,progress);
  await shown;
  const [xSha,fSha]=await Promise.all([digest35(xyz),digest35(f)]);
  check(xSha===p.xyzSha&&fSha===p.featureSha,'权重中的高斯坐标或冻结特征不匹配');
  const net=makePure11({n,xyz,adj,codes,W,weights,read14,beta01},f,'learned-odds');
  return bound={sha:p.sha,decoder:q.decoder,featureSha:fSha,graphSha:p.sha,xyz,net,scene:q.scene}
 }
 check(!q.joint,'定版不读取其它权重');""")
s=s.replace("if(bound?.sha===g.sha)return {cached:true,...bound};","if(bound?.sha===g.sha&&bound.decoder===q.decoder)return {cached:true,...bound};\n bound=null;")
s=s.replace("return bound={sha:g.sha,featureSha:", "return bound={sha:g.sha,decoder:q.decoder,featureSha:")
s=s.replace("check(q.teacher==='sam2'&&net&&Array.isArray(q.prompts),'请等待 W14 就绪');","check(q.teacher==='sam2'&&q.decoder===bound.decoder&&net&&Array.isArray(q.prompts),'请等待当前模型就绪');")
s=s.replace('   install(q.network);','').replace('  install(q.network);','')
s=s.replace("  const direct=!!q.network;","  check(!!q.network,'未载入当前版本权重');")
s=s.replace("  const dir=m.series===31?'rgb31/':'data33/';","  const dir='data33/';")
s=s.replace('!(direct&&m.series===31)','m.series!==31')
s=s.replace("  const graph=direct?initGraph(q,m,progress,shown).catch(error=>({error})):null;", "  const graph=initGraph(q,m,progress,shown).catch(error=>({error}));")
s=s.replace("engine:net?'W14':'Optical'",'engine:q.decoder')
s=s.replace('W14 与本场实际高斯不一致','定版权重与本场实际高斯不一致').replace('W14 出边','定版出边').replace('W14 图的','定版图的').replace('W14 坐标','定版坐标')
save('dataset29.js',s)

s=read('prompts29.js')
edit('// Dispatch',' const keys',"""// Input consists only of signed physical Gaussian IDs. Never transfer a selection across versions.
function initPrompts29({$,scene,variant,teacher,dispatch,display,appearance,active,modelReady,setWaiting,onDone,onError,empty,save,ms}){
""")
edit(" const layers="," const heading=", "")
edit(" function coverage(", " function edit(", "")
sub(' let switchFrame=0;\n','')
sub("let current='single',stack=[],committed=[],markers,record,loading,request,pack,valid=true,failed;", "let current='single',stack=[],committed=[],markers,record,request,pack,failed;")
edit(" // Only the displayed", " const points=", " // Editing always preserves the original camera and the physical row of each point.\n")
sub('  drawLayers();\n','')
edit(" // Warmup overlaps", " function edit(" if False else " async function send(", """ function cancel(){
  reset();pack=markers=null
 }
 function reset(){
  request?.abort();request=null;record=null;current='single';stack=committed=[];
  $('run28').hidden=true;issue();update()
 }
 function start(){
  cancel();
  const enabled=active();
  for(const id of ['prompts28','info28','record28','help28','engine28'])$(id).hidden=!enabled;
  $('exportModel').hidden=!enabled||!!GSN29.packs[scene()];
  document.body.classList.toggle('scale28',enabled);
  document.body.dataset.decoder=scene()==='local'?'local':Plans30.key();
  $('gesture').textContent=enabled?'拖动旋转 · 滚轮沿射线推拉 · Ctrl 补选 · Alt 排除':'点击选取 · 拖动旋转 · 滚轮或双指推拉相机';
  if(!enabled)return;
  const sc=scene();
  pack=Plans30.graph(sc)||BOOT.packs[sc+'-'+teacher()];markers=new Uint8Array(pack.n);
  state.title='';state.textContent='正在载入 '+heading();
 }
""")
sub("  cancelAnimationFrame(switchFrame);switchFrame=0;\n",'')
edit("   if(!valid)throw", "   onDone(", """   const inputs=Lineage32.effective(rows),key=Plans30.key(),mode=variant();
   const prompts=labels(inputs);
   const data=await dispatch(prompts,c.signal);
   if(request!==c||!active()||key!==Plans30.key())return;
   const arrived=performance.now(),chosen=inputs,out=data;
   const positives=inputs.filter(p=>p.label);
   if(!out.ids?.length||out.teacher!==teacher()||out.seed!==positives.at(-1).id||
     out.waves[0]!==positives.length||out.waves.at(-1)!==out.ids.length||out.ids.length>pack.n||
     !out.synapse||out.synapse.origin!==out.seed)throw Error('返回的选区与提示点不一致');
   if(GSN29.packs[scene()]&&(data.n!==pack.n||data.networkSha!==pack.sha||data.graphSha!==pack.graphSha||data.featureSha!==pack.featureSha))
     throw Error('突触或冻结特征与当前版本不符');
   out.synapse.mode=mode;
   committed=stack;
   const geometry=display()?.geometrySha||pack.geometrySha||BOOT.packs[scene()+'-gs']?.sha;
   const weights=GSN29.packs[scene()]||Plans30.now().joint?pack.sha:BOOT.packs[scene()+'-'+teacher()+'-syn'].sha;
   record={replay,release:mode,decoder:key,mode,teacher:teacher(),scene:scene(),weightsSha:weights,featureSha:pack.featureSha,
     prompts,geometrySha:geometry,scoringGeometrySha:geometry,time:new Date().toISOString(),rows:chosen,result:data,elapsed_ms:arrived-shot};
   ready();$('run28').hidden=false;
   const text=$('end28').previousElementSibling;
   text.textContent=replay?'切换到结果':'点击到结果';
   text.title=replay?'从切换版本到返回选区，含加载和重新传播':'从点击到解码结果返回，含拾取、线程通信及等待时间';
   $('end28').textContent=ms(arrived-shot);
   $('length28').textContent=String(data.merge?.removed||0)+' 点';
""")
edit("   const retryLevel=level;", "   request=null;stack")
edit("   issue(message,()=>{level", "   onError(message)","   issue(message,()=>send(next,performance.now(),replay));\n")
sub("(id<0&&!(Plans30.usesRay()&&id===-1&&point?.ray31))", "id<0")
edit("  if(id<0&&sourceRows()", "  if(rows.length>=limit)")
sub("if(!r.remote30&&bound.mode==='physical35')","if(GSN29.packs[r.scene])")
edit("  if(r.remote30)row", "  if(optics)row")
edit("    const ray=point.ray31", "    const u=photo?", """    if(!n&&!source)continue;
    const a=(source?point.x:x/n)+.5,b=(source?point.y:y/n)+.5;
""")
edit(" function switchVariant()", " return {input,choice")
sub("points,switchVariant,ready,", "points,ready,")
save('prompts29.js',s)

s=read('play29.js')
sub('let use28=false;\n','')
edit('const level33=h', 'const named29=', '')
sub('let waiting29=null,ticket29=0,namer29=null,carry29=null;', 'let waiting29=null,ticket29=0,carry29=null;')
edit('// Preserve the supervised defaults.', 'function dispatch29', """const control=()=>$('decoder28');
let restoredTeacher=null;
function versionChoices(){
 const field=control(),sam=teacher()==='sam2';
 if(!sam||matchingFile)field.value='v0.0';
 for(const v of field.options)v.disabled=!sam&&v.value!=='v0.0';
 field.disabled=!sam;
 field.title=sam?'切换版本时保留三维提示，独立重新传播。':'该模型仅提供 V0.0。切换到 SAM 2.1 可用全部版本。';
}
function scope29(){
 const extra=extra29();
 if(extra){
  if(!restoredTeacher)restoredTeacher=teacher();
  $('teacher').value='sam2'
 }else if(restoredTeacher){
  if(!matchingFile&&control().value==='v0.0')$('teacher').value=restoredTeacher;
  restoredTeacher=null
 }
 versionChoices();
 $('teacher').title=extra?'扩展场景使用各自的 SAM2 高斯。':'';
 $('radioHelp').hidden=$('coreExportHelp29').hidden=$('exportModel').hidden=!!extra;
 $('helpExtra29').hidden=!extra;
 $('storageNote12').textContent='可提前缓存高斯、冻结特征和三个版本的权重，切换时复用。参考照片按需读取。'
}
function syncVersion(){
 const local=scene()==='local',id=local?'PLY':version29();
 $('brandRelease').textContent='GSN STUDIO · '+id;
 document.title='Spikive '+id+' · 高斯神经元三维分割';
 if(local)return;
 const u=new URL(location.href),q=u.searchParams;
 const changedScene=q.get('scene')!==scene();
 if(changedScene)for(const k of ['view','idx','x','y'])q.delete(k);
 q.delete('level');q.delete('mode');
 if(!q.size&&scene()==='scan97'&&teacher()==='sam2'&&Plans30.key()==='v0.0')return;
 q.set('scene',scene());q.set('teacher',teacher());q.set('decoder',Plans30.key());
 if(u.href!==location.href)window.history.replaceState(null,'',u)
}
""")
sub("worker.postMessage({type:'click',ticket,prompts,teacher:teacher()})","worker.postMessage({type:'click',ticket,prompts,teacher:teacher(),decoder:Plans30.key()})")
edit("choices.scale=", "const activePack=")
sub("const visible=!!extra?.length&&(requested||Plans30.usesRay()||virtual31());", "const visible=!!extra?.length&&(requested||virtual31());")
sub('const direct35=()=>!!extra29()&&!use28;', 'const direct35=()=>!!extra29();')
sub("cloud.dataset.appearance=m.series===31?'v31':extra29()?'v30':'core';","cloud.dataset.appearance=extra29()?'extended':'core';")
sub("const label=m.series===31?'V31 光学':Plans30.usesRay()?'沿用原光学':'基准光学';", "const label='定版光学';")
sub("throw Error('当前表面与 W14 高斯不匹配')", "throw Error('当前表面与物理高斯不匹配')")
sub("if(use28||extra29()){status", "if(extra29()){status")
edit(" if(knownCloud()&&!quick&&!model.preview)prompts28.draw",'\n',""" if(knownCloud()&&!quick&&!model.preview)prompts28.draw(cctx,idbuf,w,h,dpr,null);""")
edit("    !isolated&&Plans30.usesRay()",";\n")
sub("dist=Plans30.usesRay()||dense32()?1:49;", "dist=dense32()?1:49;")
sub("if(seed<0&&(!Plans30.usesRay()||isolated))","if(seed<0)")
sub("if(seed<0&&!Plans30.usesRay())","if(seed<0)")
sub("const logKey='gsn.3d.clicks.isolated.17';","const logKey='gsn.3d.clicks.v0';")
edit(" el.title=r?'仅统计", " $('pulseMs').title='';",""" el.title='神经元结合基础时间系数与局部双向支持计算实际保留率。';
""")
sub("if(data.synapse?.mode==='W14')","if(data.synapse?.axes&&data.synapse?.outgoing)")
edit(" $('nameLabel29').textContent=", " $('read18').hidden=true;", """ $('nameLabel29').textContent='实时语义';
 $('projectionName').textContent=on?'点击后识别 · 32 维 → MLP → 159 类':'仅实例 · 不运行语言头';
 $('className').textContent=on?'点选识别类别':'点选三维实例';
 $('evidence').textContent=on?provenance18():'保留本模型的三维特征和传播结果';
""")
edit("headSha:null,gate:use28", "   direction:gate11", """headSha:null,gate:variant28(),events:data.events,
   synapseSha:Plans30.now().joint?graph29().sha:BOOT.packs[scene()+'-'+teacher()+'-syn'].sha,backbone:pack.backbone,
   variant:variant28(),decoder:Plans30.key(),instanceRelease:version29(),prompts:prompts28.points().map(({id,label})=>({id,label})),
   namer:'selected 3D features',instanceFeatureDim:32,instanceSourceSha:pack.featureSha,
   instanceSha:data.sha??null,merge:data.merge,
""")
sub("classifier:'disabled',release:18}","classifier:'disabled',release:version29()}")
edit(" let nameLoad=0;", " const row=sample18(data);", " const nameLoad=0;\n")
sub("(use28?'独立 W14 SAM2 · RADIO 对齐':provenance18())","provenance18()")
sub("+(use28?'W14 SAM2 场读取 '+ms10(nameLoad)+'。':'')","")
edit(" named29[use28?", " ++sequence18;"," named29.archive=$('name18').checked;\n")
edit("   if(use28)delete result.clock18;", "recognize18(result)","   ")
edit("function methods(){","// At most one additional scene", """function methods(){
 cameraMenu31(scene());syncVersion();
 const m=Plans30.now();
 document.body.dataset.decoder=Plans30.key();
 $('recipe29').textContent=m.joint
  ?'W / B 联合训练 · '+(m.supervised?'有掩码监督':'无掩码监督')
  :m.name+' · 定版 · '+(['sam1','sam2'].includes(teacher())?'掩码监督':'独立冻结特征');
 $('recipe29').title=extra29()?'高斯物理行直连，仅做实例分割。':'点选后独立计算语义，命名不影响实例分割。';
 $('recipe29').dataset.legacy=String(!m.joint);
 $('method').replaceChildren(new Option(control().selectedOptions[0].text,'confirm'));
 $('description').textContent=m.joint?'两个新版本使用相同的冻结特征和网络结构，联合学习突触权重 W 和接收偏置 B。掩码仅参与 V0.1-M 的训练。每次点击都在浏览器内重新传播。':choices.confirm[1]
}
""")
edit('let directCache35;', ' // Release the previous surface', 'function changeScene(first=false){\n')
sub("carry29=null;stopNamer29();stopOptical29();", "carry29=null;stopOptical29();")
sub("&&dormant12.worker.scale28===wants28()", '')
sub("if(extra29()&&!use28){", "if(extra29()){")
edit(" if(use28){\n  $('modelName')", " $('shActual').textContent='三阶方向核参与传播", """ if(Plans30.now().joint)$('finger').title=version29()+' 权重 SHA-256 '+graph29().sha;
""")
edit("const wants28=", " prompts28.start();", """function bind(first,query,switching=false){
 sensorRequest31=null;
 const keepOptics=switching&&extra29()&&loaded&&display29?.geometrySha===model?.geometrySha&&display29===Plans30.surface(scene())&&picks;
 $('name18').checked=!extra29()&&named29.archive;
""")
sub(" prompts28.start();\n flight18=null;", """ try{prompts28.start()}catch(e){
  // Do not display the last selection, even if a new manifest is missing.
  ++epoch;stopOptical29();loaded=busy=false;
  queued=query;flight18=null;point12=null;model=picks=order=idbuf=null;
  clear();methods();clearFront14();cctx.clearRect(0,0,cloud.width,cloud.height);
  $('warm28').textContent=version29()+' 无法载入';
  $('empty').hidden=false;
  fail(e);return
 }
 flight18=null;""")
sub("if(first){worker?.terminate();worker=resumed12||new Worker(extra29()?'dataset29.js':use28?'geometry28.js':'worker29.js');worker.scale28=use28;", "if(first){worker?.terminate();worker=resumed12||new Worker(extra29()?'dataset29.js':'worker29.js');")
sub("'W14 传播失败'", "'当前模型传播失败'")
sub("     if(extra29()&&!use28&&data.networkSha!==graph29()?.sha)throw Error('W14 模型与当前场景不符');","""     if(extra29()&&data.networkSha!==graph29()?.sha)throw Error('模型与当前场景不符');
     if(!extra29()&&data.synapseSha!==(Plans30.now().joint?graph29().sha:BOOT.packs[sc+'-'+t+'-syn'].sha))throw Error('权重与分割版本不匹配');""")
sub("     if(!use28){","     {")
sub("if(!use28)prompts28.ready();","prompts28.ready();")
sub("if(use28||extra29())$('semBox')","if(extra29())$('semBox')")
sub("  if(keepOptics)request.displaySha=", """  request.decoder=Plans30.key();
  if(Plans30.now().joint)request.joint=graph29();
  if(keepOptics)request.displaySha=""")
sub("  if(!use28&&extra29()){","  if(extra29()){")
edit("$('teacher').onchange=()=>{"," carry29=null;bind(", """$('teacher').onchange=()=>{
 versionChoices();
""")
edit("$('decoder28').onchange=()=>{","$('view').onchange=", """$('decoder28').onchange=()=>{
 versionChoices();
 // Replay signed prompts only, with a fresh network. A compact pending slot
 // coalesces rapid switches without ever mixing answers from two versions.
 const history=prompts28.history();
 if(history.length)carry29={scene:scene(),history,at:performance.now()};
 const canReuse=!!worker&&workerScene12===scene()&&(loaded||pending14?.worker===worker);
 bind(!canReuse,carry29?null:queued,true)
};
""")
sub("if(!loaded||busy||use28||scene()==='local')", "if(!loaded||busy||scene()==='local')")
sub("use28?version29()+'-'+variant28():semantic()?'class'+semanticClass:method()", "scene()==='local'?method():version29()")
edit(" if(Plans30.usesRay())names.push", " if(extra29())names.push")
sub("+(variant28()&&use28?variant28():'first-arrival')+", "+'first-arrival'+")
edit(" if(result?.hierarchy)names.push", " const header=['ply'", """ if(knownCloud())names.push('comment weights_sha256 '+(Plans30.now().joint||extra29()?graph29().sha:BOOT.packs[scene()+'-'+teacher()+'-syn'].sha));
""")
sub("+(use28?'optional independent ':'')+'W14 realtime MLP '","+'realtime MLP '")
sub("result?.hierarchy?'末个正点 · '+level33(result.hierarchy):","")
sub(" use28=false;carry29=null;stopNamer29();prompts28.start();"," carry29=null;prompts28.start();syncVersion();")
sub(" follow31='';\n",'')
sub("   if(data.teacher==='sam2')$('decoder28').value='w14';","   control().value='v0.0';")
sub("initPrompts29({level33,$,","initPrompts29({$,")
sub("active:knownCloud,remote:()=>use28,", "active:knownCloud,")
edit("  if(!use28){answer(data);return}", " },\n onError(", "  answer(data)\n")
edit(" const decoder=requested===", " changeScene(true)", """ const choice=Object.hasOwn(Plans30.modes,requested)?requested:'v0.0';
 control().value=teacher()==='sam2'||extra29()?choice:'v0.0';
""")
s=s.replace(';\n;\n',';\n')
save('play29.js',s)

s=read('index.html')
sub('Spikive V33S','Spikive V0.0')
sub('<span>GSN STUDIO · V33S</span>', '<span id="brandRelease">GSN STUDIO · V0.0</span>')
edit('#layers33{','/* Keep the calibrated','')
s=s.replace('body[data-decoder=v33]', 'body.scale28')
edit('#layerChoice33{','</style>','')
edit('<label id="engine28"', '   <label><span>点选示例',"""<label id="engine28" hidden><span>分割版本</span><select id="decoder28" aria-label="分割版本">
     <option value="v0.0">V0.0 · 定版</option>
     <option value="v0.1">V0.1 · 无掩码</option>
     <option value="v0.1-m">V0.1-M · 有掩码</option>
   </select></label>
""")
edit('   <div id="layers33"','   <div class="readout"><span id="points28"')
edit('   <p id="hit31"', '   <div id="run28"')
sub('<span id="metric29" title="本次查询的传播统计">传播统计</span>', '<span id="metric29" title="排除早于正点或同拍到达的高斯">冲突排除</span>')
edit('  <p class="internal" id="help28"', '  <p id="radioHelp"', """  <p class="internal" id="help28" hidden>单点会重新选取物体。按 Ctrl 或 ⌘ 补选，按 Alt 排除，Ctrl + Z 撤销，Esc 清空。最多保留 32 个点。切换同一场景的分割版本会保留提示点，用所选权重重新传播。换相机保留同一组三维高斯。</p>
  <p class="legacy28">V0.0 为原定版。选择 SAM 2.1 可以对照 V0.1 和 V0.1-M。三个版本在同一场景使用相同光学和三维行号。定版的其他模型只在原八景提供。</p>
  <p class="legacy28">正负点独立传播，同一高斯由最早到达的提示决定，正负同拍时排除。同拍指本拍输入足够，跨拍指需要前几拍留下的电位。只收表示在末拍加入选区，未继续转发。停止表示主传播达到电位上限也不能激活，末拍同样未选中。视口 SH 按钮只切换渲染颜色。</p>
  <p id="helpExtra29" hidden>扩展场景提供 SAM2 实例分割。三维视口按重建相机标定渲染，参考图保留原相机参数。</p>
""")
sub('在原八景的 W14 下，','在原八景中，')
sub('拖回本站可通过文件摘要配对场景的连接权重。','拖回本站可通过文件摘要配对定版的连接权重。')
sub('<script src="optics31.js"></script>','<script src="joint01.js"></script>')
s=re.sub(r'(src|href)="([\w-]+\.(?:js|css))(?:\?v=\w+)?"',lambda m:m[1]+'="'+m[2]+'?v='+sha256((new/m[2]).read_bytes()).hexdigest()[:16]+'"' if m[2]!='joint01.js' else m[0],s)
save('index.html',s)

