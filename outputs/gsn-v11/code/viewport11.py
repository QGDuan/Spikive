from frontend11 import *
s=(dst/'index.html').read_text()
for k,v in [('>SAM 1<','>SAM 1 · H<'),('>SAM 2.1<','>SAM 2.1 · L<'),('>DINOv3<','>DINOv3 · L<'),('C-RADIOv3','C-RADIOv4-H'),('1152 维 SigLIP2','1536 维 SigLIP2-g'),('三维语义 · MLP → SigLIP2','三维语义 · MLP → SigLIP2-g')]:
 s=s.replace(k,v)
s=change(s,'首次触发时按邻点的方向和特征生成突触，实例解码不读取二维掩码。','离线用上一版 SAM1 的随机三维脉冲学习共享连接。点选时用当前点云的特征给连接加权，沿球谐突触传播。无需读取照片中的掩码。')
s=s.replace('拖回本站导出的模型可恢复点选。','拖回本站可通过文件摘要配对场景的连接权重。')
s=s.replace('四个模型共用一套三维传播规则。','八个场景、四个模型共用一套三维传播规则。')
(dst/'index.html').write_text(s)
s=(dst/'model11.js').read_text().replace('244228','264836').replace('33 160 1152','33 128 1536')
s=s.replace("'comment Source SHA256 '","'comment Backbone '+meta.backbone,'comment Source SHA256 '")
(dst/'model11.js').write_text(s)
p=Z/'code/legacy11.js'
s=p.read_text().replace('hidden=160','hidden=128').replace('d=1152','d=1536').replace('244228','264836')
(dst/'latent11.js').write_text(s)
s=(dst/'play11.js').read_text().replace('1152','1536').replace('244228','264836').replace('SigLIP2/1536','SigLIP2-g/1536').replace("→ SigLIP2'","→ SigLIP2-g'")
s=s.replace("gsn.3d.clicks.11'","gsn.3d.clicks.11g'")
s=s.replace("gate:gate11.mode,direction:gate11.direction,gateThreshold:gate11.threshold,gateLow:gate11.low", "gate:data.learned?'attention3':'local',backbone:activePack().backbone,direction:gate11.direction,gateThreshold:data.seedThreshold,gateLow:data.twoThreshold,keyMs:data.anchorMs")
s=s.replace("' 拍 · 双门限 '+(gate11?.low??0).toFixed(2)+' / '+(gate11?.threshold??0).toFixed(2)", "' 拍 · '+(data.learned?'突触注意力':'局部特征')+' '+(data.twoThreshold??0).toFixed(2)+' / '+(data.seedThreshold??0).toFixed(2)")
s=s.replace(" $('modelName').textContent=sc+'/'+t+'.ply';"," $('modelName').textContent=sc+'/'+t+'.ply';$('modelName').title=activePack().backbone;")
a=s.index(" $('policyDetail').textContent=");b=s.index('\n',a)
s=s[:a]+""" $('policyDetail').textContent='用当前模型自己的高斯特征选择 3 路突触输入。响应低于 1/3 停止，达到 2/3 只需一个完整脉冲，中间区域累加本拍和上一拍。没有共同激活历史时，用当前特征的近邻与随机分布估计门限。局部边按 1 + u·v 加权，同响应组内另有远端环。';"""+s[b:]
(dst/'play11.js').write_text(s)
