from pathlib import Path
import json,csv,numpy as np,shutil
R=Path(__file__).resolve().parents[1];V=R/'viewer'
def read(k):
    with (R/'metrics'/k).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
kk=lambda t:(t['scene'],int(t['idx']))
data=[t for t in read('check.csv') if t['click']=='0' and t['source']=='True']
metrics={(kk(t),t['method']):float(t['iou']) for t in read('spatial.csv') if t['click']=='0' and t['source']=='True'}
c=[]
for t in data:
    s,i=kk(t);seed=int(t['seed'])
    if seed<0:continue
    d=np.load(R/'models'/f'{s}_sh.npz')
    c.append(dict(scene=s,name=t['name'],seed=seed,i=i,trust=float(t['trust']),w=d['L2'][seed].astype(float).flatten().tolist(),r=float(d['r'][seed,0]),local=metrics[((s,i),'pulse')],raw=metrics[((s,i),'L2')]))
c.sort(key=lambda x:0 if x['scene']=='scan97' else 1 if x['name']=='圆桌面' else 2 if x['name']=='窗 09' else 3)
a=(V/'direction.js').read_text()
f=a[a.index('function responseSH'):a.index('function sourceField')]
v=a[a.index('let fieldYaw'):a.index('function updateField')].replace("$('lobe')","$('球面')").replace("||$('bodySH').hidden","")
v=v[:v.index(" $('shellValue')")]+"""
 $('radius').textContent=shells[radialBand]+'　·　ρ = '+focusField.r.toPrecision(4);
 $('coef').textContent=focusField.w.slice(radialBand*9,radialBand*9+9).map(v=>v.toFixed(5)).join('　');
 [...$('slices').children].forEach((b,i)=>b.classList.toggle('active',i===radialBand))
}
"""
v+=a[a.index(" const c=$('lobe');let drag"):a.index(" $('collapse').onclick")].replace("$('lobe')","$('球面')").replace("$('bandButtons')","$('slices')")
v+="""
choices.forEach((a,k)=>$('target').add(new Option(a.scene+' · '+a.name,k)));
function update(){
 let a=focusField=choices[+$('target').value];
 let use=a.trust>=.7;
 $('what').textContent='GS #'+a.seed+'　·　'+(use?'球谐发放':'回退同拍');
 $('flow').innerHTML=[['同拍 IoU',a.local,'#ffc273'],['球谐 IoU',a.raw,'#6ff2c5'],['训练拟合',a.trust,'#84befa']].map(([k,n,color])=>'<div class="track"><span>'+k+'</span><div class="line"><i style="background:'+color+';width:'+100*n+'%"></i></div><b>'+n.toFixed(3)+'</b></div>').join('');
 $('desc').textContent='此处 IoU 取点击机位。拟合分数'+(use?'达到':'未达到')+' 0.70。点击上方链接后，可在解码菜单里切换「SH · 仅球谐」和「GSN · 同拍脉冲」。';
 $('live').href='./index.html?scene='+a.scene+'&i='+a.i+'&mode=shCheck';
 drawField()
}
$('target').onchange=update;update()
"""
(V/'inspect.js').write_text("const $=id=>document.getElementById(id),choices="+json.dumps(c,ensure_ascii=False,separators=(',',':'))+";\n"+f+v)
shutil.copy2(R/'code/note.html',V/'synapse.html')
p=V/'viewer.js'
p.write_text('\n'.join(" $('labLink').href='./synapse.html';" if "$('labLink').href=" in line else line for line in p.read_text().splitlines())+'\n')
p=V/'index.html';p.write_text(p.read_text().replace('href="./theory.html">原实验 ↗','href="./synapse.html">突触原理 ↗'))
