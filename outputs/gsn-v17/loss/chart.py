"""Descriptive paired sensitivity, respecting the shared room/lounge scene."""
from summary17 import D,read,np,csv
from itertools import combinations_with_replacement
from collections import Counter
from math import factorial,prod
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':['DejaVu Sans','Noto Sans CJK JP'],'axes.unicode_minus':False,'font.size':11})
rows=read(D/'branches.csv')
scenes=['bonsai','garden','horse','lounge','room','scan24','scan97','truck']
configs=['native','soft','low','old_pair','half','cosine','rational','conditional']
names=['原始 100 / 0.85','25 / 0.85','100 / 0.60','25 / 0.60','原权重减半','1 − 余弦','有理式','条件归一']
def a(k,field):
    return np.array([np.mean([float(r[field])for r in rows if r['scene']==s and r['arm']==k])for s in scenes])
def groups(n):
    w=[];p=[]
    for b in combinations_with_replacement(range(n),n):
        q=np.bincount(b,minlength=n)
        w.append(q/n)
        p.append(factorial(n)/prod(factorial(z)for z in q)/n**n)
    assert np.isclose(np.sum(p),1.)
    return np.array(w),np.array(p)
def ci(v,gr):
    w,p=gr
    y=w@v;order=y.argsort()
    return np.r_[v.mean(),y[order][np.searchsorted(p[order].cumsum(),[.025,.975])]]
env=groups(7);scene=groups(8)
values=[]
for field in ['psnr','ssim','alpha','edge_mae','coverage']:
    for k in configs:
        for ref in ['rgb','native','R17']:
            v=a(k,field)-a(ref,field)
            u=np.r_[v[:3],v[3:5].mean(),v[5:]]
            values.append(dict(arm=k,reference=ref,metric=field,**dict(zip('mean low high env_mean env_low env_high'.split(),[*ci(v,scene),*ci(u,env)]))))
with (D/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,list(values[0]))
    w.writeheader()
    w.writerows(values)

def panel(ax,title,caption):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors='#476079',pad=6)
    ax.text(0,1.125,title,transform=ax.transAxes,size=15,weight='bold',color='#102E43')
    ax.text(0,1.045,caption,transform=ax.transAxes,size=10.8,color='#476079')
ink='#102E43';green='#007D72';red='#B65530';blue='#3657AC';muted='#476079'
fig=plt.figure(figsize=(15,7.4),facecolor='#F3F7FA')
fig.text(.038,.92,'语义监督会让表面变薄吗？',size=23,color=ink,weight='bold')
fig.text(.038,.865,'8 个场景   /   4 路冻结特征   /   同一 R17 起点   /   各自更新 15 次不透明度   /   每组重放 43 个机位 × 4 模型',size=12,color=muted)
ax=fig.add_axes([.148,.185,.367,.525]);panel(ax,'相对纯 RGB 的留出 PSNR 变化','单位为 dB。圆点为场景等权均值，线段为按场景重抽的中央 95%。')
ax.set_ylim(-.58,7.58);ax.set_yticks(range(8),names[::-1])
ax.set_xlim(-.010,.0048)
ax.axvline(0,color=muted,lw=1.25)
ax.grid(axis='x',color='#DFE8EE',linewidth=.7)
for j,k in enumerate(configs):
    r=next(r for r in values if r['arm']==k and r['reference']=='rgb' and r['metric']=='psnr')
    y=7-j;c=red if j==0 else blue if j<7 else green
    ax.plot([r['low'],r['high']],[y,y],color=c,lw=2)
    ax.scatter([r['mean']],[y],s=63,c=c,zorder=6)
    ax.text(.00443,y,f"{r['mean']:+.5f}",va='center',ha='right',color=c,size=10)
ax=fig.add_axes([.61,.185,.344,.525]);panel(ax,'哪些场景改变了遮挡？','纵轴为合成不透明度较纯 RGB 的变化，单位为百分点。')
x=np.arange(8)
for k,dx,c,n in [('native',-.17,red,'原始语义损失'),('conditional',.17,green,'消除共同缩放梯度')]:
    ax.bar(x+dx,100*(a(k,'alpha')-a('rgb','alpha')),.31,color=c,label=n)
ax.set_axisbelow(True);ax.grid(axis='y',color='#DFE8EE');ax.axhline(0,lw=1,color=muted)
ax.set_xticks(x,scenes,rotation=24,ha='right',size=10)
ax.legend(loc='lower right',frameon=False,fontsize=10)
fig.text(.038,.043,'两条语义损失都按表面贡献加权。条件归一减小了遮挡变化，平均 PSNR 仍未追平纯 RGB。该结果仅适用于这轮局部续训。',size=12,color=ink)
fig.savefig(D/'loss.png',dpi=150)
