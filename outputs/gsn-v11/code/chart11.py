"""Accuracy of the public replay; source-only plots, no additional sites."""
import csv,json,statistics
from pathlib import Path
import cairo
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'metrics'
def rows(p):
    return list(csv.DictReader(p.open(encoding="utf-8-sig")))
def aggreg(p):
    return {(r['teacher'],r['group']):float(r['iou'])*100 for r in rows(p)}
v=aggreg(ROOT.parent/'gsn-v10/metrics/g10_WZ.csv')
a=aggreg(D/'p11_U0release.csv');w=aggreg(D/'p11_W11release.csv')
m={r['teacher']:int(r['top1'])for r in rows(D/'r4_W11release_summary.csv')if r['mode']=='release'and r['scene']=='all'}
fields={c:aggreg(D/('u11_'+c+'_bi.csv'))['sam1','all']for c in ['U0','E0','J1','UA','UP']}
T=['sam1','sam2','dinov3','radio']
width,height=1340,824
image=cairo.ImageSurface(cairo.FORMAT_RGB24,width,height)
ctx=cairo.Context(image)
bg='#f3f6f4';ink='#102f34';muted='#486465';teal='#0f7969';gold='#965121'
def color(c):ctx.set_source_rgb(*(int(c[i:i+2],16)/255 for i in [1,3,5]))
def box(x,y,w,h,c):
    color(c);ctx.rectangle(x,y,w,h);ctx.fill()
def string(x,y,s,size=18,c=ink,b=False,align='left'):
    ctx.select_font_face("Noto Sans CJK SC",0,1 if b else 0);ctx.set_font_size(size);color(c)
    s=str(s)
    width=ctx.text_extents(s)[4]
    ctx.move_to(x-({'left':0,'center':.5,'right':1}[align])*width,y);ctx.show_text(s)
def f(x):return f'{x:.2f}'
box(0,0,width,height,bg);box(0,0,width,131,ink)
string(46,55,'三维点选分割   /   八个真实场景',32,'#f3fafa',True)
string(46,100,'相同射线与几何，统一的双向传播规则。主组取 43 个物体各一次中心点击，另列 DTU。',18,'#c3dada')
string(1290,55,'GSN    11',26,'#8ce3c1',True,'right')
string(1290,98,'实例 IoU  %     /     类别首选  次',17,'#c3dada',False,'right')
box(36,155,1268,314,'#ffffff')
for x,h in zip([62,350,491,632,768,902,1039,1201],['点云特征','昨日网页','本次原始','本次网页','小物体','大物体','换视角','类别首选']):
    string(x,191,h,17,muted,True,'center' if x>62 else 'left')
for i,(t,label)in enumerate(zip(T+['mean'],['SAM 1   ViT-H','SAM 2.1   Hiera-L','DINOv3   ViT-L/16','C-RADIOv4-H','四模型均值'])):
    y=211+50*i
    if i==4:box(36,y-2,1268,56,'#e3f1eb')
    else:box(56,y-3,1226,1,'#dde7e5')
    string(62,y+30,label,19,ink,i==4)
    for x,n in [(350,v[t,'all']),(491,a[t,'all']),(632,w[t,'all']),(768,w[t,'small']),(902,w[t,'large']),(1039,w[t,'B'])]:
        string(x,y+30,f(n),20,teal if x==632 else ink,x==632 or i==4,'center')
    string(1201,y+30,f"{m[t]} / 56" if i<4 else f'{sum(m[t]for t in T)} / 224',19,muted,i==4,'center')
string(49,499,'昨日主干含 DINOv3-S 与 C-RADIOv3-B。小、大、换视角依次为 26、17、34 个目标。类别首选按可映射名称统计。',16,muted)
box(36,532,616,247,'#ffffff');box(672,532,632,247,'#ffffff')
string(58,568,'SAM1 原生上采样能否保留边界？',21,ink,True)
string(697,568,'单独检查容易串选的目标',21,ink,True)
for i,(key,title) in enumerate([('U0','自带上采样 32 维'),('E0','仅编码器 256 维'),('J1','双路融合到 32 维'),('UP','错移子像素相位')]):
    y=609+37*i
    string(58,y,title,16)
    box(243,y-14,300,14,'#eaf1ef');box(243,y-14,300*fields[key]/60,14,teal if i==0 else '#8ba5a3')
    string(622,y,f(fields[key]),17,ink,True,'right')
string(58,758,'这一组只用基础脉冲，排除旧版三维活动监督。',15,muted)
for x,h in zip((704,1053,1250),('网页模型均值','昨日','本次')):
    string(x,606,h,16,muted,False,'left'if x==704 else 'right')
for i,(key,label)in enumerate([('horse','horse'),('garden','garden'),('scan24','scan24   16 扇窗'),('scan97','scan97   上罐 · 4 视角')]):
    y=644+i*35
    string(704,y,label,17,ink)
    string(1053,y,f(v['mean',key]),18,muted,False,'right')
    string(1250,y,f(w['mean',key]),18,teal,True,'right')
string(48,809,'离线用旧 SAM1 的三维脉冲作监督，各模型用自己的点云特征响应。这里衡量已建场景回放，尚未验证陌生场景零样本迁移。',15,muted)
image.write_to_png(str(ROOT/'checks/results11.png'))

