from plot22 import plt,pd,np,J,R,ink,green,soft,orange,blue,grid
from pathlib import Path

def horse():
    H=J/'horse'
    x=pd.read_csv(H/'long.csv').set_index('arm')
    cases=['D19','Bound15','Bound30']
    f={k:np.load(R/'horse'/(k+'.npz')) for k in cases}
    labels=['留出照片','D19 起点','15,000 步','30,000 步']
    fig=plt.figure(figsize=(13.5,7.35))
    fig.text(.043,.915,'horse  /  独立追加的长程压力测试',fontsize=22,weight='bold')
    fig.text(.043,.852,'上排固定第一张留出照片（机位 55）。下排以该场六个留出机位等权，比较真实渲染与来源变化。',color=soft)
    for i,label in enumerate(labels):
        ax=fig.add_axes([.043+.231*i,.463,.221,.284])
        ax.imshow(f[cases[i-1]]['rgb'] if i else f['D19']['photo'])
        ax.set_axis_off()
        ax.set_title(label,fontsize=13,color=green if i==3 else ink,weight='bold',pad=8)
    x=x.loc[cases]
    base=x.iloc[0]
    metrics=[('psnr','PSNR 变化  /  dB',blue),
        ('tv_uid','完整 UID 总变差  /  %',orange),
        ('coverage','覆盖率变化  /  百分点',green)]
    for j,(field,name,c) in enumerate(metrics):
        ax=fig.add_axes([.095+.312*j,.122,.223,.21])
        y=np.arange(2)
        vals=(x[field].values[1:]-base[field])*(1 if field=='psnr' else 100)
        scale=max(abs(vals).max(),1.e-6)
        high=max(0,vals.max())+.35*scale
        low=min(0,vals.min())-.42*scale
        ax.set_xlim(low,high)
        ax.barh(y,vals,color=c,height=.45)
        for i,v in enumerate(vals):
            ax.text(v+.032*np.sign(v)*scale,i,f'{v:+.5f}' if field!='tv_uid' else f'{v:.3f}',fontsize=10.5,
                 va='center',ha='right' if v<0 else 'left')
        ax.set_yticks(y,['15k','30k']);ax.set_ylim(1.55,-.55)
        ax.axvline(0,color=soft,lw=.8)
        ax.set_title(name,fontsize=13,pad=12,weight='bold')
        ax.locator_params(axis='x',nbins=4)
        grid(ax)
    fig.text(.043,.027,'该场在短程中平均 PSNR 降幅最大，预先指定固定配方复测。分割网络、测试集点击和外部先验均未参与训练。',color=soft,fontsize=11)
    fig.savefig(H/'pressure.webp',dpi=150,facecolor='white',pil_kwargs={'quality':94})
    plt.close(fig)
if __name__=='__main__':horse()
