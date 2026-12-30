"""Generate the browser layer from the sealed three-version shell. Never write its source or any trained asset."""
from pathlib import Path
import hashlib,json,subprocess,re
O=Path(__file__).resolve().parents[2]
old=O/'gsn-v0-1-release/ray'
dest=O/'gsn-v01-direct-release/ray'
assert old.resolve()!=dest.resolve()
def read(name):return (old/name).read_text()
def emit(name,value):
 assert name in ['plans30.js','cachetools29.js','dataset29.js','multi29.js','prompts29.js','spine29.js','surface29.js','play29.js','index.html']
 p=dest/name
 assert p.is_file() and p.stat().st_nlink==1
 if p.read_text()==value:return
 temp=p.with_name(p.name+'.stage')
 assert not temp.exists()
 temp.write_text(value)
 if name.endswith('.js'):subprocess.run(['node','--check'],input=value,text=True,check=True)
 temp.replace(p);print(name,len(value))
def sub(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b,1)
def span(a,b,t):
 global s
 i=s.index(a);j=s.index(b,i);s=s[:i]+t+s[j:]

prev=json.loads(read('joint01.js').split('=',1)[1].strip().rstrip(';'))
pins={k:{sc:p['sha'] for sc,p in prev[oldkey].items()} for k,oldkey in [('v0.1','v0.1'),('v0.0-wb','v0.1-m')]}
assert len(pins['v0.0-wb'])==len(pins['v0.1'])==28
s=read('plans30.js')
sub('All three','All four')
sub("  'v0.1-m':{id:'V0.1-M',name:'V0.1-M',joint:true,supervised:true}", """  'v0.0-wb':{id:'V0.0-WB',name:'V0.0-WB',joint:true,supervised:true,archived:true},
  'v0.1-m':{id:'V0.1M',name:'V0.1M',joint:true,supervised:true,direct:true}""")
span(' function graph(sc){','})();',""" // Never identify the previous Mask graph by its reused label alone.
 const pinned=Object.freeze("""+json.dumps(pins,separators=(',',':'))+""");
 const previous=(sc,sha)=>!!sha&&pinned['v0.0-wb'][sc]===sha;
 function historical(row){
   if(!row||row.teacher!=='sam2'||!previous(row.scene,row.synapseSha||row.weightsSha)||
      [row.synapseSha,row.weightsSha,row.result?.networkSha].some(x=>x&&!previous(row.scene,x)))return row;
   if(String(row.decoder||row.variant||row.release).toLowerCase()!=='v0.1-m')return row;
   const next={...row,decoder:'v0.0-wb'};
   for(const key of ['gate','variant','instanceRelease','release','mode'])if(row[key]?.toLowerCase?.()==='v0.1-m')next[key]='V0.0-WB';
   return next
 }
 function graph(sc,request=key()){
   const m=modes[request];
   if(!m.joint)return GSN29.w14[sc];
   const p=typeof Joint01!=='undefined'&&Joint01[request]?.[sc];
   const f=surface(sc)||BOOT.packs[sc+'-sam2'];
   if(!p||!f||p.mode!==(m.direct?'direct01':'joint01')||p.scene!==sc||p.version!==request||p.n!==f.n||p.sha!==p.graphSha||
       (m.direct?previous(sc,p.sha)||p.sha===pinned['v0.1'][sc]:p.sha!==pinned[request][sc])||
       (surface(sc)&&(p.xyzSha!==f.xyzSha||p.geometrySha!==f.geometrySha))||
       !/^[a-f0-9]{64}$/.test(p.sha))throw Error(m.name+' 当前场景权重缺失或不匹配');
   return p
 }
 return {modes,key,now,surface,graph,previous,historical}
""")
emit('plans30.js',s)

s=read('cachetools29.js')
sub("['v0.1','v0.1-m']", "['v0.1','v0.0-wb','v0.1-m']")
emit('cachetools29.js',s)

s=read('dataset29.js')
sub("['v0.0','v0.1','v0.1-m']", "['v0.0','v0.1','v0.0-wb','v0.1-m']")
sub('  const p=q.joint;',"""  const p=q.joint,direct=q.decoder==='v0.1-m';""")
sub("p.mode==='joint01'", "p.mode===(direct?'direct01':'joint01')")
sub('const {xyz,adj,codes,W,f,weights,read14,beta01}=','const {xyz,adj,codes,W,f,weights,read14,beta01,direct01}=')
sub("  const net=makePure11({n,xyz,adj,codes,W,weights,read14,beta01},f,'learned-odds');","""  const net=direct?makeDirect01({n,xyz,adj,direct01},f):
   makePure11({n,xyz,adj,codes,W,weights,read14,beta01},f,'learned-odds');
  check(!!net.d.direct01===direct,'分割网络类型不符');""")
emit('dataset29.js',s)

s=read('multi29.js')
span('// W14 multi-prompt','function predictMany29',"""// Keep the signed first-arrival rule across all four versions. The direct
// model emits spikes only. Only the archived models have terminal readout.
""")
s=s.replace("out.ids.length-out.events.terminal","out.ids.length-(out.events.terminal||0)")
sub("const terminal=out.merge?0:out.events.terminal;", "const terminal=out.merge?0:(out.events.terminal||0);")
sub('path.size-path.events.terminal','path.size-(path.events.terminal||0)')
sub("return {...fan,mode:'W14',origin:seed", "return {...fan,direct01:!!d.direct01,origin:seed")
emit('multi29.js',s)
s=read('prompts29.js')
sub("   out.synapse.mode=mode;", """   if(!!out.synapse.direct01!==!!Plans30.now().direct)throw Error('当前网络与突触类型不符');
   out.synapse.mode=mode;""")
emit('prompts29.js',s)

s=read('play29.js')
sub('三个版本的权重','四个版本的权重')
sub(" q.delete('level');q.delete('mode');"," q.delete('level');q.delete('mode');q.delete('synapseSha');q.delete('weightsSha');")
sub("records.push(rec)","records.push(Plans30.historical(rec))")
sub("let restoredTeacher=null;", "let restoredTeacher=null;\nlet pinnedLink=null;")
sub(" try{prompts28.start()}catch(e){", """ try{
  prompts28.start();
  if(pinnedLink){
   const requested=pinnedLink;pinnedLink=null;
   const sha=graph29()?.sha||BOOT.packs[scene()+'-'+teacher()+'-syn']?.sha;
   if(requested.some(value=>value!==sha))throw Error('链接权重与当前场景或版本不匹配')
  }
 }catch(e){\n  pinnedLink=null;""")
sub("const choice=Object.hasOwn(Plans30.modes,requested)?requested:'v0.0';","""const signed=params.get('synapseSha')||params.get('weightsSha');
 if(signed)pinnedLink=[...params.getAll('synapseSha'),...params.getAll('weightsSha')];
 const choice=requested==='v0.1m'?'v0.1-m':requested==='v0.1-m'&&Plans30.previous(scene(),signed)?'v0.0-wb':Object.hasOwn(Plans30.modes,requested)?requested:'v0.0';""")
sub(" el.title='神经元结合基础时间系数与局部双向支持计算实际保留率。';",""" const direct=!!data.synapse?.direct01;
 if(direct)el.textContent='首拍全场刺激 · 局部最多 3 拍'+(el.textContent?' · '+el.textContent:'');
 el.title=direct?'保留率 ρ 决定上一拍局部电位保留多少。首拍刺激由点击种子发出，覆盖全场。':'神经元结合基础时间系数与局部双向支持计算实际保留率。';""")
sub("+' · 只收 '+format(data.events.terminal||0)+","+(direct?'':' · 只收 '+format(data.events.terminal||0))+")
sub(" }else $('trace').title='';",""" }else $('trace').title='';
 if(direct)$('trace').title+=($('trace').title?' ':'')+'跨拍表示首拍刺激与本拍局部输入仍不足，加入之前保留的局部电位才放电。';""")
sub(""" $('pulseMs').title='';
 const dt=data.propagateMs,rate=""",""" $('pulseMs').title=direct?'首拍全场 '+ms10(data.anchorMs)+' · 局部传播 '+ms10(data.propagateMs)+'。含正负点各路，不含冲突合并。':'';
 $('rate').title=direct?'每秒放电数包含全场首拍和后续局部脉冲，不含提示种子。':'';
 const dt=direct?data.anchorMs+data.propagateMs:data.propagateMs,rate=""")
sub(" if(data.events)$('shActual').textContent=", """ if(direct){
   const {first,same,cross,wait,stop}=data.events;
   $('trace').textContent='首拍 '+format(first)+' · 局部同拍 '+format(same-first)+' · 跨拍 '+format(cross)+' · 未放电 '+format(wait+stop)
 }
 if(data.events)$('shActual').textContent=""")
sub(" if(data.events)$('shActual').textContent=", " if(Number.isFinite(data.events?.decay))$('shActual').textContent=")
sub("      $('shActual').textContent='三阶方向核 · 基础衰减 ρ = '+gate11.rho.toFixed(3)","      if(Number.isFinite(gate11.rho))$('shActual').textContent='三阶方向核 · 基础衰减 ρ = '+gate11.rho.toFixed(3)")
sub("propagateMs:data.propagateMs??data.propagate_ms,poolingMs:data.pooled.ms","""propagateMs:data.synapse?.direct01?data.anchorMs+data.propagateMs:data.propagateMs??data.propagate_ms,
   ...(data.synapse?.direct01?{globalPulseMs:data.anchorMs,localPulseMs:data.propagateMs}:{}),poolingMs:data.pooled.ms""")
sub(" $('recipe29').textContent=m.joint",""" $('recipe29').textContent=m.direct?'W / B 联合训练 · 仅掩码损失':m.archived?'原掩码版 · W / B 联合训练':m.joint""")
span(" $('description').textContent=m.joint?",'\n}',""" $('description').textContent=m.direct?'V0.1M 使用原始冻结特征，从头联合学习突触权重 W 和接收偏置 B。训练只使用掩码监督损失。首拍由种子向全场发出脉冲。随后沿每个神经元的 12 个物理近邻传播，最多 3 拍，无地址分组。只有当首拍刺激与本拍局部输入不足、还需历史局部电位才能放电时，才记为跨拍。选区只包含实际放电的高斯。':
  m.archived?'V0.0-WB 保留此前有掩码监督的联合训练权重和地址分组。':
  m.joint?'V0.1 使用冻结特征和地址分组，在无掩码监督下联合学习 W 和 B。':choices.confirm[1]""")
sub(" $('policyDetail').textContent='每个高斯沿", " $('policyDetail').textContent=Plans30.now().direct?'三阶方向核表征局部 12 个物理邻点。选区仅由真实放电构成。':'每个高斯沿")
emit('play29.js',s)

s=read('spine29.js')
sub("'三阶方向核 · #'+f.origin","(f.direct01?'局部三阶方向核 · #':'三阶方向核 · #')+f.origin")
sub("f.total_out+' 条实际出边'", "f.total_out+(f.direct01?' 条局部出边':' 条实际出边')")
emit('spine29.js',s)
s=read('surface29.js')
sub("const extra='其中 '", "const extra=data.fan.direct01?'这里仅展示局部 12 个方向，电流系数为边权乘以 (1 + 特征余弦相似度) / 2。首拍激活来自全场刺激，局部脉冲在随后三拍传播。':'其中 '")
sub("+' 个核邻点，实际出边 '+", "+' 个核邻点，'+(data.fan.direct01?'局部出边 ':'实际出边 ')+")
sub("近邻直通和远端边另计。", "此处仅展示局部方向。")
sub("末梢大小随基础权重 W 变化","末梢大小随实际出边权重 W 变化")
span('  if(kernel&&data.fan.free30)','  queueDraw()', '')
sub('.filter((m,i)=>!f.free30||f.axes[i].some(Boolean))','')
emit('surface29.js',s)
s=read('index.html')
sub('     <option value="v0.1-m">V0.1-M · 有掩码</option>',"""     <option value="v0.0-wb">V0.0-WB · 原掩码版</option>
     <option value="v0.1-m">V0.1M · 无地址分组</option>""")
sub('选择 SAM 2.1 可以对照 V0.1 和 V0.1-M。三个版本','原来的掩码联合训练版现名 V0.0-WB，权重不变。选择 SAM 2.1 可对照全部四个版本。四个版本')
sub('只收表示在末拍加入选区，未继续转发。停止表示主传播达到电位上限也不能激活，末拍同样未选中。','V0.1M 只保留真实放电的高斯。其余版本中「只收」表示在末拍加入选区，未继续转发。')
s=re.sub(r'(src|href)="([\w-]+\.(?:js|css))\?v=[0-9a-f]+"',lambda m:m[1]+'="'+m[2]+'?v='+hashlib.sha256((dest/m[2]).read_bytes()).hexdigest()[:16]+'"',s)
emit('index.html',s)
