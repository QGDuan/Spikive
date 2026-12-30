"""Render real projected members and unmodified SAM2 references as aligned quantitative panels."""
from pathlib import Path
import numpy as np, json, csv, os, sys,hashlib,cv2
import matplotlib as mp
mp.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from analysis import J,T,M,read,hd,verify,ARMS
cv2.setNumThreads(1)
def text(x):return hashlib.sha256(x.tobytes()).hexdigest()
font='/usr/share/fonts/opentype/noto/NotoSansCJK-'
normal=FontProperties(fname=font+'Regular.ttc')
bold=FontProperties(fname=font+'Bold.ttc')
ink='#122D45';sub='#4D6674';jade='#00FFD3';gold='#FFCE31';white='#ffffff'
def image(s,v):
    c=next(z for z in cameras[s]if z['view']==int(v))
    info=images[(s,int(v))]
    assert hd(c['source'])==info['image_sha']
    img=cv2.cvtColor(cv2.imread(c['source']),cv2.COLOR_BGR2RGB)
    assert text(img)==info['rgb']
    return img
def label(f,x,y,t,size,col=ink,heavy=False,ha='left'):
    f.text(x,y,t,fontsize=size,color=col,fontproperties=(bold if heavy else normal),va='center',ha=ha)
def unpack(mask,im):
    return np.unpackbits(mask,count=im.shape[0]*im.shape[1]).reshape(im.shape[:2]).astype(bool)
def draw_mask(a,m,color):
    if not m.any():return
    layer=np.ma.masked_where(~m,m)
    a.imshow(layer,cmap=ListedColormap([color]),alpha=.36,interpolation='nearest',vmin=0,vmax=1,origin='upper')
    if m.all():return
    a.contour(m.astype(float),levels=[.5],colors=['#0D2730'],linewidths=1.9)
    a.contour(m.astype(float),levels=[.5],colors=[color],linewidths=1.15)
def panel(fig,left,top,width,height,img,center=None,zoom=False,mask=None,color=jade,source=False):
    a=fig.add_axes([left,top-height,width,height],facecolor='#e6eaf0')
    a.imshow(img,interpolation='bilinear',origin='upper')
    h,w=img.shape[:2]
    if mask is not None:draw_mask(a,mask,color)
    x,y=center
    if source:
        a.scatter([x],[y],s=80,c='#0f2436',edgecolors='w',lw=1.15,zorder=7)
        a.scatter([x],[y],s=39,c=gold,edgecolors='#182939',lw=.5,zorder=8)
    if zoom:
        cw=147;ch=82
        l=max(0,min(w-cw,int(x)-cw//2));t=max(0,min(h-ch,int(y)-ch//2))
        a.set_xlim(l-.5,l+cw-.5);a.set_ylim(t+ch-.5,t-.5)
    else:
        a.set_xlim(-.5,w-.5);a.set_ylim(h-.5,-.5)
    a.set_axis_off()
if __name__=='__main__':
    cameras=read(T/'judge/cameras.json')
    with (T/'judge/images.csv').open(encoding='utf-8-sig') as p:
        images={(z['scene'],int(z['view'])):z for z in csv.DictReader(p)}
    preview='--preview'in sys.argv
    root=M/'work'if preview else J
    if '--out'in sys.argv:root=Path(sys.argv[sys.argv.index('--out')+1])
    scenes=read(J/'examples.json')
    arms=ARMS[:1] if preview else ARMS[:3]
    frames={'V0.0':verify('baseline').query("batch=='main'")}
    if not preview:
        scores=verify('trial')
        for a in arms[1:]:frames[a]=scores[(scores.batch=='main')&(scores.arm==a)]
    f=plt.figure(figsize=(17,13.45),facecolor='#f7f9fc')
    label(f,.028,.961,'一次三维点击，换个视角看分割',22,heavy=True)
    label(f,.969,.958,'Spikive   /   SAM2.1 Large',14,sub,True,'right')
    label(f,.029,.922,'黄色点为唯一输入。金色是换角后同一照片上的 SAM2 参考，青色是原三维成员的可见区域。每格 IoU 在换角后的完整画幅上计算。',11.6,sub)
    start=.112;wd=.168;step=.173;ht=.118
    for j,title in enumerate(['三维点击位置','同角 SAM2',*arms]):label(f,start+step*j+wd/2,.881,title,14,heavy=True,ha='center')
    captions=[]
    for j,(s,i,name) in enumerate(scenes):
        rows=frames['V0.0']
        p=rows[(rows.scene==s)&(rows.i==i)]
        src=p[p.source==1].iloc[0];tar=p[p.source==0].sort_values('view').iloc[0]
        u,v=int(src["view"]),int(tar["view"])
        srcimg=image(s,u); tgtimg=image(s,v)
        top=.856-j*.1352
        zoom=s=='d_kitchen'
        label(f,.028,top-.030,name,13.2,heavy=True)
        label(f,.028,top-.054,s,10.2,sub,True)
        label(f,.028,top-.078,f'相机 {u} → {v}',9.8,sub)
        label(f,.028,top-.10,'局部放大'if zoom else '完整画幅',9.4,sub)
        x,y=int(tar.x),int(tar.y)
        with np.load(T/f'judge/references/{s}_{v}.npz') as ref:t=ref[f'{x}_{y}'][int(tar.k)]
        assert text(t)==tar.ref
        ref=unpack(t,tgtimg)
        panel(f,start,top,wd,ht,srcimg,(int(src.x),int(src.y)),zoom,source=True)
        panel(f,start+step,top,wd,ht,tgtimg,(x,y),zoom,ref,gold)
        for k,arm in enumerate(arms):
            m=frames[arm];row=m[(m.scene==s)&(m.i==i)&(m["view"]==v)].iloc[0]
            with np.load(M/('baseline'if arm==arms[0]else 'trial')/f'{s}.npz')as z:r=z[row['mask']]
            assert text(r)==row['mask']
            pred=unpack(r,tgtimg)
            assert abs((pred&ref).sum()/max(1,(pred|ref).sum())-row.iou)<1.e-12
            left=start+step*(2+k)
            panel(f,left,top,wd,ht,tgtimg,(x,y),zoom,pred,jade)
            f.text(left+wd-.005,top-ht+.007,f'IoU  {row.iou*100:.1f}%',fontsize=9.8,color=white,fontproperties=bold,ha='right',va='bottom',bbox=dict(facecolor='#11293f',boxstyle='round,pad=.28',ec='none',alpha=.91))
            captions.append(dict(scene=s,i=i,src=u,src_x=int(src.x),src_y=int(src.y),target=v,name=name,arm=arm,iou=float(row.iou),mask=row['mask'],reference=row.ref,member=row.member))
    label(f,.028,.025,'主组回归样例。每点展示相机编号最小的换角，分割时不再点击。原重建和扩展重建使用各自的点击与照片，行间不作同像素比较。',10.4,sub)
    f.savefig(root/'comparison.png',dpi=80 if preview else 148)
    with (root/'examples.csv').open('w',encoding='utf-8-sig')as out:
        w=csv.DictWriter(out,fieldnames=captions[0].keys());w.writeheader();w.writerows(captions)
