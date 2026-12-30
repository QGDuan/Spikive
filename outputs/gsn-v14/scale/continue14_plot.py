"""Display matched differences with shared axes for each teacher."""
from chart14 import *
import json
from matplotlib.lines import Line2D
fig,axs=plt.subplots(2,3,figsize=(15.5,8.4),sharex=True)
fig.subplots_adjust(left=.077,bottom=.163,right=.968,top=.77,hspace=.40,wspace=.25)
figline(fig,.036,.939,'scan97   /   同一个罐头，继续优化 2,000 步',22)
figline(fig,.036,.885,'每个模型各用自己的冻结特征和 15 个教师视角。固定 175,112 个高斯及点击激活的 ID，所有变化均相对第 0 步。',12,muted)
for i,(title,c,ls)in enumerate([('直接更新',red,'-'),('按训练视角估计可信度后更新',teal,'-')]):
    x=.037+i*.165
    fig.add_artist(Line2D([x,x+.025],[.83,.83],lw=2.5,color=c,linestyle=ls,transform=fig.transFigure))
    figline(fig,x+.034,.83,title,11,c)
figline(fig,.53,.83,'虚线为训练集 PSNR，实线为本轮持出的 6 台相机。',10.8,muted)
frames=[]
for i,t in enumerate(('sam1','sam2')):
    for j,(col,title)in enumerate([('held_psnr','RGB 质量变化（dB）'),('iou','区域 IoU 变化（百分点）'),('boundary_f2','轮廓 F1 变化（百分点）')]):
        ax=axs[i,j];ax.set_facecolor('#F6F9FC')
        ax.axhline(0,color='#8091A1',lw=.9)
        ax.grid(axis='y',color='#DCE3EB',lw=.75);ax.set_axisbelow(True)
        for k in ax.spines:ax.spines[k].set_visible(False)
        ax.tick_params(labelcolor=muted,labelsize=10.5,length=0,pad=6)
        ax.set_xticks([0,500,1000,1500,2000]);ax.set_xlim(-25,2120)
        ax.set_ylim([(-.31,.51),(-.08,.13),(-.1,.33)][j])
        ax.set_title(t.upper()+'   ·   '+title,loc='left',fontsize=12,pad=12,color=ink)
        if i:ax.set_xlabel('续训步数',color=muted,fontsize=10.5)
        for p,c in [('',red),('safe_',teal)]:
            f=pd.read_csv(base/f'continue14_{p}{t}.csv')
            assert len(f)==7 and f.iloc[-1].step==2000 and f.selection_sha.nunique()==1 and f.feature_sha.nunique()==1
            scale=1 if j==0 else 100
            ax.plot(f.step,(f[col]-f.iloc[0][col])*scale,color=c,lw=2.0,marker='o',ms=4.5)
            if not j:
                ax.plot(f.step,f.train_psnr-f.train_psnr.iloc[0],color=c,lw=1.4,ls='--',marker='o',ms=3.1)
                f['method']=p+t
                if p:
                    d=json.loads((base/f'continue14_{p}{t}_gate.json').read_text())
                    f['mean_trust']=d['mean']
                frames.append(f)
figline(fig,.036,.067,'一次点击，四个投影。更新可信度用训练集相机两折互换估计，每折 360 步。六个持出视角在更早的几何训练中用过。',11,muted)
figline(fig,.036,.029,'本实验只验证几何与外观续训，未重建传播图或改变激活集合。两模型的轮廓 F1 变化均低于 0.30 个百分点。',11,muted)
fig.savefig(base/'continue14.png',dpi=135)
pd.concat(frames,ignore_index=True).to_csv(base/'continue14.csv',index=False,encoding='utf-8-sig')
