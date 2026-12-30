from pathlib import Path
Z=Path(__file__).resolve().parents[1]
src=Z.parent/'gsn-v10/ray'
dst=Z/'ray'
def change(s,a,b):
 assert a in s,a
 return s.replace(a,b)
s=(src/'model10.js').read_text()
s=change(s,'function modelBlob10(m,f,scene,teacher,meta){','function modelBlob11(m,f,scene,teacher,meta,head){\n if(!head||head.byteLength!==244228)throw Error("缺少选区特征读出权重");')
s=change(s,"'element vertex '+n,...keys.map(k=>'property float '+k),'end_header'", """'comment GSN11 MLP 33 160 1152 '+meta.mlpSha,
   'element vertex '+n,...keys.map(k=>'property float '+k),'element gsn_readout 244228','property uchar data','end_header'""")
s=change(s,"return new Blob(parts","parts.push(head);return new Blob(parts")
s+="\nif(typeof module!=='undefined')module.exports={modelBlob11};\n"
(dst/'model11.js').write_text(s)
s=(src/'index.html').read_text().replace('play9.js','play11.js').replace('boot10.js','boot11.js').replace('model10.js','model11.js').replace('latent10.js','latent11.js')
s=change(s,'实例解码含候选选择和脉冲传播。','四个模型共用一套三维传播规则。首次触发时按邻点的方向和特征生成突触，实例解码不读取二维掩码。')
s=change(s,'类别是选中实例的语义预测。C-RADIOv3 将三维特征映射到 SigLIP2 空间，点选后再与词表比余弦。','模型文件自带学习的 MLP。只在点选后对激活高斯的 32 维向量取均值，再投影到 1152 维 SigLIP2 空间并匹配词表。对齐教师为 C-RADIOv3，类别由当前点云预测。')
s=change(s,'拖入与源文件哈希一致的 PLY 会启用对应教师的传播图。','网页模型还带有语义读出权重。拖回本站导出的模型可恢复点选。拖入配套原始 PLY 时，传播改用文件中的全精度位置与特征。')
s=change(s,'含 32 维特征和三阶颜色球谐','含 32 维特征、三阶颜色球谐和语义 MLP')
s=change(s,'<div id="ranking"></div>','<div id="ranking"></div>')
s=change(s,'<div id="semBox" hidden>','<div id="semBox" hidden>\n   <div id="projectionName" style="font-size:12px;letter-spacing:.03em;color:#a7c6bd;margin-bottom:6px">三维语义 · MLP → SigLIP2</div>')
(dst/'index.html').write_text(s)
s=(src/'play9.js').read_text()
s=change(s,"const choices={confirm:['同拍脉冲','每个模型各自生成候选和突触。先选支持同一物体的候选，再按输入证据逐拍判断是否传播。']};","""const choices={confirm:['球谐脉冲','四路只更换高斯及其权重。对每个高斯找 12 个近邻，补上缺失的反向边。同一组几何近邻按三维特征与方向建立突触，逐拍激活，前沿清空即停止。']};
let mlpBytes=null,matchingFile=null,cloudKind='rvq',wordTask=null,gate11=null;
const knownCloud=()=>!!BOOT.packs[scene()+'-'+teacher()];
const activePack=()=>BOOT.packs[scene()+'-'+teacher()];
function words11(){
 if(!wordTask)wordTask=W10read(BOOT.latent.vocabulary,'','auto').catch(e=>{wordTask=null;return {error:e.message}});
 return wordTask
}""")
s=change(s,"!labels&&teacher()!=='radio'","!labels&&!knownCloud()")
s=change(s,"teacher()!=='radio'","!knownCloud()")
s=change(s,"'三维特征 · C-RADIOv3 × SigLIP2'","'三维选区 · 32 维 → MLP → SigLIP2'")
s=s[:s.index('function payload(sc)')]+"""function payload11(head,n){
 const t=words11();
 return t.then(raw=>raw.error?raw:Latent11.unpack(head,raw,n)).catch(e=>({error:e.message}))
}
const logKey='gsn.3d.clicks.11';
"""+s[s.index('let records=[];'):]
s=change(s,"rec?.teacher==='radio'&&rec.feature?.length===1152","rec?.teacher&&rec.feature?.length===1152")
s=change(s,"'候选选择 '+ms10(data.anchorMs)+'　·　'+(data.waves.length-1)+' 拍'+(engine==='simd'?'　·　SIMD':'')","'双向脉冲 · '+(data.waves.length-1)+' 拍 · 双门限 '+(gate11?.low??0).toFixed(2)+' / '+(gate11?.threshold??0).toFixed(2)")
s=change(s,"else if(teacher()==='radio')recognize(data)","else if(knownCloud())recognize(data)")
s=change(s,'Latent10.match(bank,data.ids)','Latent11.match(bank,data.pooled)')
s=change(s,"' 个有效高斯'+\n   (hit.contrast&&hit.contrast!==semanticClass?' · 去除场景共同方向后为'+classes[hit.contrast].zh:'')","' 个有效高斯'")
s=change(s,"contrast:classes[hit.contrast]?.en,","")
s=change(s,"feature:Array.from(hit.feature),space:'C-RADIOv3-B/3D/siglip2/1152d',plySha:BOOT.packs[scene()+'-radio'].plySha,codebook:BOOT.latent['radio3d_'+scene()].sha,","""sourceFeature:Array.from(data.pooled.mean),feature:Array.from(hit.feature),space:'GSN11/3D/MLP/SigLIP2/1152',cloudKind,
   sourceFeatureSha:activePack().featureSha,plySha:activePack().plySha,headSha:activePack().mlpSha,
   gate:gate11.mode,direction:gate11.direction,gateThreshold:gate11.threshold,gateLow:gate11.low,steps:data.waves.length-1,""")
s=change(s,"teacher()==='radio'?$('semMs')","knownCloud()?$('semMs')")
s=change(s,"对邻域各方向的共现支持 q 按 1 + u·v 平滑，形成一阶球谐方向核。是否接收还取决于同拍输入和学习到的停止门。","邻居间的相似度按 1 + u·v 做方向加权。与种子的相似度低于下限时停止，达到上限只需一个完整脉冲。两者之间允许本拍和上一拍的输入相加。双门限由当前点云的近邻与随机点自动估计。")
s=change(s,"latent=t==='radio'?payload(sc):null;","latent=null;mlpBytes=null;gate11=null;words11();")
s=change(s,"new Worker('decode9.js')","new Worker('decode11.js')")
s=change(s,"picks=data.picks;engine=data.engine||'js';loaded=true;","""mlpBytes=data.head;gate11=data.policy;
     if(!mlpBytes||mlpBytes.byteLength!==244228||!gate11)throw Error('点云与三维读出不匹配');
     latent=payload11(mlpBytes,data.n);
     picks=data.picks;engine=data.engine||'js';loaded=true;""")
s=change(s,"const blob=modelBlob10(model,data.features,sc,t,BOOT.packs[sc+'-'+t]);","const blob=modelBlob11(model,data.features,sc,t,BOOT.packs[sc+'-'+t],mlpBytes);")
s=change(s,"current.postMessage({type:first?'load':'teacher',scene:sc,teacher:t,manifest:BOOT.packs,cameras:catalog[sc]})","""const owned=matchingFile?.key===sc+'-'+t?matchingFile:null;
  cloudKind=owned?.kind||'rvq';matchingFile=null;
  current.postMessage({type:first?'load':'teacher',scene:sc,teacher:t,manifest:BOOT.packs,cameras:catalog[sc],file:owned?.file})""")
s=change(s,"if(!entry||entry.plySha!==data.sha)","if(!entry||![entry.plySha,entry.webSha].includes(data.sha))")
s=change(s,"thread.terminate();finish();exitLocal();","""thread.terminate();finish();exitLocal();
   matchingFile={key:data.scene+'-'+data.teacher,kind:data.sha===entry.plySha?'native':'web',file};""")
s=change(s,"'已匹配源 PLY · 在线传播图'","data.sha===entry.plySha?'已匹配 · 原文件全精度传播':'已匹配 · 网页 PLY 与 MLP'")
s=change(s,"if(m.plySha&&file.size===m.n*440+2893){","if(m.plySha&&(file.size===m.n*440+2893||file.size===m.webBytes)){")
s=change(s,'known.push({scene,teacher,sha:m.plySha})','known.push({scene,teacher,sha:file.size===m.webBytes?m.webSha:m.plySha})')
s=change(s,"$('semBox').hidden=!labels&& !knownCloud()".replace('&& ','&&'),"$('projectionName').hidden=!knownCloud();$('semBox').hidden=!labels&&!knownCloud()")
(dst/'play11.js').write_text(s)
