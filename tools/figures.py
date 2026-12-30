"""Generate deterministic, data-only vector figures for GitHub and offline reading."""
from pathlib import Path
import csv, json
from html import escape
from statistics import mean
R=Path(__file__).resolve().parents[1]
DOC=R/'docs'
def records(name):
    with (DOC/'results'/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
keys=[r['name'] for r in json.loads((R/'versions/models.json').read_text())['versions']]
scores={(r['mode'],r['subset'],r['metric']):[float(r[k]) for k in keys] for r in records('scores_pct.csv')}
navy='#112c40';muted='#526979';line='#d7e2ec';paper='#f5f8fb'
ink=['#145da5','#007964','#6243a3','#b74815']
wash=['#edf5ff','#e7f7f2','#f4efff','#fff2ea']
svg=[]
def rect(x,y,w,h,bg,rad=9,border='none'):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{bg}" stroke="{border}"/>')
def txt(x,y,s,size=19,c=navy,bold=False,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{650 if bold else 400}" fill="{c}" text-anchor="{anchor}">{escape(str(s))}</text>')
def edge(x,y,to,c):
    svg.append(f'<path d="M{x} {y}H{to}m-7 -6 7 6 -7 6" fill="none" stroke="{c}" stroke-width="2"/>')
def start(h,title,desc):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="1248" height="{h}" viewBox="0 0 1248 {h}" role="img" font-family="Inter, Noto Sans CJK SC, MiSans, Microsoft YaHei, sans-serif"><title>{escape(title)}</title><desc>{escape(desc)}</desc>')
    rect(0,0,1248,h,'#ffffff',0)
    txt(32,46,title,29,navy,True);txt(32,80,desc,18,muted)
def end(name):
    (DOC/name).write_text('\n'.join(svg+['</svg>','']))
def flow():
    start(758,'Spikive    /    从冻结特征到三维实例','共用输入为同一套重建、每个高斯的 32 维冻结特征和几何邻接。Mask 只在离线环节出现。')
    columns=[(30,151),(204,225),(452,264),(739,236),(998,220)]
    for (x,w),h in zip(columns,['版本','初始连接','训练信号','点击后的传播','成员判定']):
        txt(x+8,129,h,18,muted,True)
    rows=[
    [('V0.0','W14 定版'),('多视角 Mask 分组','共激活估计有向 W₀'),('固定 W₀','单独拟合接收参数'),('地址投票与方向核','按拍累积电荷'),('过阈放电','终端补选，不再传播')],
    [('V0.0-WB','继承定版'),('继承 V0.0 地址','复用稀疏表 W₀'),('特征与 Mask 各半','校正 W 并更新条件 B'),('更新投票与方向核','按拍累积电荷'),('过阈放电','沿用定版终端读出')],
    [('V0.1','无掩码主线'),('多视角特征响应','重建地址与 W₀'),('连续特征软目标','校正 W 并更新条件 B'),('新地址与方向核','按拍累积电荷'),('过阈放电','沿用定版终端读出')],
    [('V0.1M','独立直连'),('每个高斯独立','初始 W 和 B 为零'),('仅 Mask 监督','学习点对 W 与条件 B'),('首拍全场计算','最多三拍局部传播'),('只保留实际放电','无终端补选')]]
    for row,idx in enumerate([0,2,1,3]):
        y=151+125*row;c=ink[idx]
        for j,((x,w),(a,b)) in enumerate(zip(columns,rows[row])):
            rect(x,y,w,101,c if not j else wash[idx],10)
            txt(x+14,y+39,a,21 if not j else 19,'white' if not j else c,True)
            txt(x+14,y+72,b,17,'white' if not j else navy)
            if j<4:edge(x+w+4,y+51,x+w+18,c)
    rect(30,657,1188,78,paper)
    txt(50,688,'受控对照',18,navy,True)
    txt(167,688,'V0.0 → V0.0-WB 固定初始图，检查联合训练的净变化。',18)
    txt(167,717,'V0.1 → V0.1M 同时改变训练信号、连接结构与读出，差值无法单独归因于 Mask。',18)
    end('framework.svg')
def result():
    start(664,'同一点换视角    /    28 个重建的结果','每个重建等权。每次只在三维点一次，使用其余视角对应的 SAM2 掩码作为参照。单位为 %。')
    for j,key in enumerate(keys):
        rect(40+265*j,111,17,17,ink[j],4)
        txt(68+265*j,127,key,20,ink[j],True)
    for t,(sub,met,title) in enumerate([('all','iou','换角 IoU'),('large','recall','大物召回'),('small','iou','小物 IoU'),('cap','iou','罐盖 IoU')]):
        x=32+t*299
        rect(x,163,283,355,paper)
        txt(x+20,201,title,21,navy,True)
        for v in [0,50,100]:
            y=467-v*2.16
            svg.append(f'<path d="M{x+16} {y}h251" stroke="{line}"/>')
        values=scores['cross',sub,met]
        for j,v in enumerate(values):
            cx=x+48+j*62;y=467-v*2.16
            rect(cx-17,y,34,467-y,ink[j],4)
            txt(cx,y-10,f'{v:.2f}',16,ink[j],v==max(values),'middle')
            txt(cx,496,['0.0','0.1','WB','0.1M'][j],15,muted,False,'middle')
    txt(35,561,'V0.0-WB 的换角 IoU 均值最高，28 个重建中有 13 个提高、15 个下降。',20,navy,True)
    txt(35,599,'V0.1M 的大物召回最高。罐盖表现优于 V0.0-WB，仍低于 V0.0。罐盖仅有同一场景的 9 次点击。',18,muted)
    txt(35,635,'465 次三维点击    /    781 次换角    /    19 个物理来源    /    历史回归',17,muted)
    end('scores.svg')
if __name__=='__main__':
    flow()
    result()
