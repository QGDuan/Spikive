"""Fixed six cross-view diagnostics. Draw directly from checked prediction bitmaps."""
from pathlib import Path
import os,sys,csv,hashlib,json
import numpy as np,pandas as pd
C=Path(__file__).resolve().parent
O=C.parent
J=O/'spikive-01-direct/judge'
T=O/'spikive-v33/judge'
sys.path.insert(0,str(J))
import examples as template
from examples import image,panel,normal,bold,label,ink,jade,gold,white,sub,unpack,text,plt
def draw(budget,caption):
    root=C/'results'/('W14-'+budget)
    root.mkdir(parents=True,exist_ok=True)
    template.cameras=json.loads((T/'cameras.json').read_text())
    with (T/'images.csv').open(encoding='utf-8-sig') as f:
        template.images={(r['scene'],int(r['view'])):r for r in csv.DictReader(f)}
    old=pd.read_csv(J/'views.csv')
    meta=old[(old.arm=='V0.0')&(old.batch=='main')]
    data=pd.read_csv(C/'play/views.csv')
    data=data[(data.batch=='main')&(data.arm=='full')&(data.basis=='w14')&(data.budget==budget)]
    links=pd.read_csv(C/'clicks.csv',keep_default_na=False)
    links=links[(links.batch=='main')&(links.basis=='w14')&(links.budget==budget)].set_index(['scene','i','mode'])
    cases=json.loads((J/'examples.json').read_text())
    modes=['V0.0','V0.1','V0.2','V0.3']
    cols=2+len(modes)
    figure=plt.figure(figsize=(3.30*cols+2.3,13.5),facecolor='#F6F8FC')
    label(figure,.024,.962,'单击一次后换角比较    /    '+caption,22,heavy=True)
    label(figure,.978,.961,'Spikive    /    SAM 2.1',15,sub,True,'right')
    label(figure,.025,.922,'第一列黄点是唯一的输入。第二列金色为新视角的 SAM2 参考。青色是各模型三维选区的可见部分，数字为该视角的全图 IoU。',12.8,sub)
    start=.093;step=(.983-start)/cols;wd=step-.004;ht=.120
    for i,title in enumerate(['源视角点击','换角参考',*modes]):label(figure,start+step*i+wd/2,.883,title,14,heavy=True,ha='center')
    notes=[]
    with np.load(C/'play/registered.npz') as bank:
        for j,(s,i,name) in enumerate(cases):
            r=meta[(meta.scene==s)&(meta.i==i)]
            a=r[r.source==1].iloc[0];b=r[r.source==0].sort_values('view').iloc[0]
            u,v=int(a['view']),int(b['view']);x,y=int(b.x),int(b.y)
            orig,tar=image(s,u),image(s,v)
            with np.load(T/f'references/{s}_{v}.npz') as f:ref=f[f'{x}_{y}'][int(b.k)]
            assert text(ref)==b.ref
            truth=unpack(ref,tar)
            top=.857-j*.1352;zoom=s=='d_kitchen'
            for yoff,desc in enumerate([name,s,f'相机 {u} → {v}','局部放大' if zoom else '完整画幅']):
                label(figure,.024,top-.028-.023*yoff,desc,13.5 if yoff==0 else 10,ink if yoff==0 else sub,yoff<2)
            panel(figure,start,top,wd,ht,orig,(int(a.x),int(a.y)),zoom,source=True)
            panel(figure,start+step,top,wd,ht,tar,(x,y),zoom,truth,gold)
            for c,mode in enumerate(modes):
                selected=data[(data.scene==s)&(data.i==i)&(data['view']==v)&(data['mode']==mode.lower())]
                assert len(selected)==1
                row=selected.iloc[0]
                mask=bank[row['mask']]
                assert text(mask)==row['mask'] and row.seed==a.seed
                pred=unpack(mask,tar)
                assert abs((pred&truth).sum()/(pred|truth).sum()-row.iou)<1e-9
                left=start+step*(c+2)
                panel(figure,left,top,wd,ht,tar,(x,y),zoom,pred,jade)
                figure.text(left+wd-.005,top-ht+.007,f'{row.iou*100:.1f}%',fontsize=10,color=white,fontproperties=bold,ha='right',va='bottom',bbox=dict(facecolor='#11293f',alpha=.92,boxstyle='round,pad=.29',edgecolor='none'))
                url=links.loc[(s,i,mode.lower()),'url']
                notes.append(dict(scene=s,i=i,budget=budget,label=name,src=u,x=int(a.x),y=int(a.y),seed=a.seed,target=v,version=mode,iou=row.iou,mask=row['mask'],ref=b.ref,url=url))
    assert len(notes)==6*len(modes)
    label(figure,.025,.026,'六个历史样例固定源点击和换角。每列共享 W14 底图和终端。所有接收器都用冻结特征训练，未追加 Mask 损失。',11.6,sub)
    figure.savefig(root/'comparison.png',dpi=120)
    figure.savefig(root/'preview.png',dpi=42)
    plt.close(figure)
    pd.DataFrame(notes).to_csv(root/'examples.csv',index=False,encoding='utf-8-sig')
    print(budget,'projected and checked',len(notes))
if __name__=='__main__':
    draw('matched','定版同步数')
    import shutil
    for name in ('comparison.png','examples.csv'):shutil.copyfile(C/'results/W14-matched'/name,C/name)
