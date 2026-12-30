"""Plot recorded budget usage, physical row counts and observed throughput."""
import numpy as np
import pandas as pd
from plots21 import plt,ink,blue,teal,red,pale,muted,J

def draw():
    out=J/'budget'
    b=pd.read_csv(out/'Budget30/trajectory.csv')
    p=pd.read_csv(J/'native/scan97_sam1.csv')
    assert np.array_equal(p.step,b.step) and b.step.iloc[-1]==30000
    x=b.step/1000
    fig,axs=plt.subplots(2,2,figsize=(14,9))
    fig.subplots_adjust(left=.076,right=.975,top=.822,bottom=.132,hspace=.50,wspace=.18)
    fig.text(.038,.955,'约束透明度之后，切面面积仍能增长',fontsize=21,weight='bold',va='top')
    fig.text(.039,.904,'scan97  ·  SAM1  ·  原生 30,000 步  ·  灰线为四次全局不透明度重置，虚线右侧的拓扑固定',fontsize=12,color=muted,va='top')
    for ax in axs.flat:
        for tick in [3,6,9,12]:
            ax.axvline(tick,color='#CCD8E0',lw=1,zorder=0)
        ax.axvline(15,color='#617883',ls='--',lw=1,zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=pale,lw=.7)
        ax.set_xticks([0,5,10,15,20,25,30])
        ax.set_xlim(0,30.4)
        ax.tick_params(axis='both',labelsize=10)
        ax.set_xlabel('更新步数  /  千步',fontsize=10)
    a=axs[0,0]
    a.set_title('每个来源占初始值的比例，按来源均分',loc='left',fontsize=12.5,weight='bold')
    a.plot(x,b.mass_fraction,color=blue,lw=2,label='透明度 × 面积')
    a.plot(x,b.peak_fraction,color=teal,lw=2,label='中心透明度')
    a.set_ylim(0,1.03)
    a.legend(ncol=2,loc='upper right',fontsize=10)
    a=axs[0,1]
    a.set_title('相对峰值加权的切面面积倍率',loc='left',fontsize=12.5,weight='bold')
    d=b.mass_fraction/b.peak_fraction
    a.plot(x,d,color=red,lw=2)
    a.axhline(1,color=muted,lw=.8)
    for t in [15000,30000]:
        y=d[b.step==t].iloc[0]
        a.scatter(t/1000,y,color=red,s=33,zorder=3)
        a.annotate(f'{y:.2f} 倍',(t/1000,y),xytext=(-9,7 if t==15000 else -14),
                   textcoords='offset points',ha='right',color=red,size=11)
    a.set_ylim(bottom=0)
    a=axs[1,0]
    a.set_title('中心透明度小于 0.05 的物理行占比  /  %',loc='left',fontsize=12.5,weight='bold')
    a.plot(x,p.low/p.n_out*100,color=blue,lw=1.7,label='仅保身份')
    a.plot(x,b.low/b.n_out*100,color=red,lw=1.7,label='增加家族上限')
    a.set_ylim(0,102)
    a.legend(ncol=2,loc='lower right',fontsize=10)
    a=axs[1,1]
    a.set_title('约束组每百步实际用时  /  秒',loc='left',fontsize=12.5,weight='bold')
    q=b[b.step>=100]
    elapsed=q.seconds.diff().fillna(q.seconds)
    a.plot(q.step/1000,elapsed,color=teal,lw=1.8)
    a.set_ylim(bottom=0)
    fig.text(.038,.05,'面积倍率是当前切面面积与初始母体面积之比，按相对中心透明度加权。低于剪枝阈值不一定不可见，像素的截断值是 1/255。',fontsize=10.8,color=muted)
    fig.text(.038,.023,'实际时长受并发负载影响，仅报告训练过程，不能由图中关系推断变化全部来自几何。',fontsize=10.8,color=muted)
    fig.savefig(out/'trend.png',dpi=125)
    plt.close(fig)

if __name__=='__main__':
    draw()
