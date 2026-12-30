"""Make an independent, double-clickable research viewer based on the local lab."""
from pathlib import Path
import zlib,base64,json,numpy as np,shutil,sys
ROOT=Path(__file__).resolve().parents[1]
ORIG=ROOT.parent/'gsn-lab/offline'
DEST=ROOT/'viewer'
def data():
    table={}
    for sc in ['scan97','scan24','garden','truck','room','bonsai','horse','lounge']:
        d=np.load(ROOT/'models'/f'{sc}_sh.npz')
        quality=np.load(ROOT/'models'/f'{sc}_trust.npy')
        b=d['r'].astype('<f4').tobytes()+d['L2'].astype('<f2').tobytes()+quality.tobytes()
        assert len(b)==77*len(quality)
        stream=zlib.compress(b,5);files=[]
        for ind,i in enumerate(range(0,len(stream),4<<20)):
            path=f'context/sh-{sc}-{ind}.bin';files.append('./'+path)
            (DEST/(path+'.js')).write_text('supplyPart("./'+path+'","'+base64.b64encode(stream[i:i+(4<<20)]).decode()+'");')
        table[sc]=dict(n=len(quality),crc=zlib.crc32(b),parts=files)
    (DEST/'fields.js').write_text('const fields='+json.dumps(table,separators=(',',':'))+';')
def viewer():
    for p in ['viewer.js','index.html','engine.js','drop.js','viewer.css']:
        shutil.copy2(ORIG/p,DEST/p)
    p=DEST/'index.html';s=p.read_text().replace('三维点选工作台','球谐突触实验').replace('原理与实验 ↗','原实验 ↗')
    pane="""<div id="synapse" hidden><div class="flex apart"><strong>突触方向响应</strong><button id="collapse" aria-label="折叠方向图">−</button></div>
<div id="bodySH"><canvas width="428" height="360" id="lobe" aria-label="三维球谐方向响应，拖动旋转"></canvas>
<div id="bandButtons" class="flex"></div><div id="shellValue"></div><div class="scaleSH"></div>
<div class="flex apart labels"><span>抑制</span><span>阈值 0.5</span><span>激活</span></div>
<div id="readoutSH"></div><small>拖动旋转球面 · 选择不同距离层</small></div></div>"""
    s=s.replace('<div id="wait"',pane+'<div id="wait"').replace('<script src="viewer.js">','<script src="fields.js"></script><script src="direction.js"></script><script src="viewer.js">')
    s=s.replace('<h3>切换真实场景</h3>','''<h3>球谐突触实验</h3><p>选中任意高斯，左上角显示它对周围各方向的响应。颜色变暖表示响应增强，白色曲线表示发放阈值。球面在独立的世界坐标系中，可拖动旋转。每层用 9 个二阶实球谐系数。ρ 是训练正例距离的第 90 百分位，各层的外边界依次为 0.35ρ、0.70ρ、ρ 和 1.50ρ。未知或超出支持范围的方向应谨慎解读。</p>
<p>「SH · 仅球谐」按高斯中心的方向和距离直接判定，切换机位不重复计算。「SH · 可靠性检查」在预先验证的拟合分数低于 0.70 时退回局部同拍，当前判定会显示在方向图下。分数来自另一批训练接收点与原视角表输出的平滑 IoU，不是人工参考上的正确率。</p>
<p>视角掩码仅用于球谐拟合和前期检查。两种 SH 模式不查询旧的多视角候选，其他解码方法可在下拉框中另行比较。当前原型查遍三维中心，尚未做射线加速。此版本是单独的本地实验，原报告页对应上一版。</p><h3>切换真实场景</h3>''')
    p.write_text(s)
    p=DEST/'engine.js';s=p.read_text().replace("const modeMap={neural:","const modeMap={shCheck:'SH · 可靠性检查',shOnly:'SH · 仅球谐',neural:")
    s=s.replace("  if(isContext(mode))return", "  if(mode==='shCheck'||mode==='shOnly')return queryField(this,seed,mode);\n  if(isContext(mode))return")
    p.write_text(s)
    p=DEST/'viewer.js';s=p.read_text().replace("d.name==='scan97'?'bank':'gsn'", "d.field?'shCheck':'gsn'")
    s=s.replace('modes(allowed,first','modes(d.field?allowed:allowed.filter(k=>!k.startsWith("sh")),first')
    s=s.replace('   activateData(data,first);',"""   await attachField(data,job.signal);
   if(ticket!==pid)return;
   activateData(data,first);""")
    s=s.replace(' if(!ans)$(\'counter\')',' updateField(d,ans);\n if(!ans)$(\'counter\')')
    s=s.replace("   animate++;ans=", "   animate++;ans=")
    s=s.replace(" $('scales').replaceChildren();let groups=ans?.groups", " $('scales').hidden=!!ans?.mode.startsWith('sh');\n $('scales').replaceChildren();let groups=ans?.mode.startsWith('sh')?[]:ans?.groups")
    p.write_text(s)
    p=DEST/'drop.js';s=p.read_text().replace('const loaded=await readScene(file);localGraphs','const loaded=await readScene(file);await attachField(loaded);localGraphs').replace('   d=loaded;cloud=', '   await attachField(loaded);d=loaded;cloud=')
    s=s.replace("$('scales').hidden=!!d.custom;","$('scales').hidden=!!d.custom||!!ans?.mode.startsWith('sh');")
    p.write_text(s)
    shutil.copy2(ROOT/'code/direction.js',DEST/'direction.js')
    with open(DEST/'viewer.css','a') as f:f.write((ROOT/'code/direction.css').read_text())
if __name__=='__main__':
    if 'data' in sys.argv:
        shutil.copytree(ORIG,DEST,dirs_exist_ok=True)
        data()
    else:viewer()
