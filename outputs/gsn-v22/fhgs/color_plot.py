"""Show the registered DC substitution in the original camera order and the MSE decomposition."""
from plot22 import J,plt,pd,np,ink,green,orange,soft,blue,light
from matplotlib.ticker import MaxNLocator
groups=['optimized','other_train','held']
names=['本次反传','其余训练','留出']
colors=[green,orange,blue]
def show():
    allframes=pd.concat([pd.read_csv(s/'measure/decomposition/dc.csv') for s in [J,J/'horse']],ignore_index=True)
    table=pd.read_csv(J/'tables/dc.csv')
    fig=plt.figure(figsize=(13.5,7.4))
    fig.text(.052,.913,'固定三维几何后，学到的颜色能否适应其它视角？',fontsize=21,weight='bold')
    fig.text(.052,.854,'固定 SAM1 30k 的全部物理几何和高阶外观，替换同一来源的颜色常数。每个点对应一张相机照片。',color=soft)
    for i,(field,c) in enumerate(zip(names,colors)):
        fig.text(.055+.116*i,.782,'●  '+field,color=c,weight='bold')
    fig.text(.623,.782,'平均误差变化  /  $10^{-6}$',weight='bold')
    fig.text(.808,.782,'●  代价',color=orange)
    fig.text(.892,.782,'●  方向收益',color=green)
    ymax=np.ceil(allframes.change.abs().max()*10.4)/10
    xmin=min(0,table.alignment.min()*1e6)
    xmax=max(table.power.max(),table.alignment.max())*1.e6
    span=xmax-xmin
    for j,sc in enumerate(['scan97','horse']):
        d=allframes[allframes.scene==sc].sort_values('view')
        t=table[table.scene==sc].set_index('split').loc[groups]
        b=.475-.338*j
        ax=fig.add_axes([.112,b,.417,.221])
        ax.set_title(sc+'  /  逐机位 PSNR 变化（dB）',fontsize=13,weight='bold',pad=10)
        ax.set_ylim(-ymax,ymax)
        ax.set_xlim(d['view'].min()-1,d['view'].max()+1)
        ax.axhline(0,color=soft,lw=.75)
        for g,col in zip(groups,colors):
            f=d[d.split==g]
            ax.vlines(f['view'],0,f.change,color=col,lw=1,alpha=.44)
            ax.scatter(f['view'],f.change,color=col,s=23)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=9,integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4,symmetric=True))
        ax.grid(axis='y',color=light)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both',length=0,pad=6,labelsize=10)
        ax.spines['bottom'].set_visible(False)
        ax=fig.add_axes([.663,b,.279,.221])
        ax.set_xlim(xmin-.135*span,xmax+.13*span)
        ax.axvline(0,color=soft,lw=.75)
        ax.set_ylim(2.6,-.6)
        ax.set_yticks(np.arange(3),[f'{name}  {int(n)} 张' for name,n in zip(names,t.n)])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='both',length=0,pad=8,labelsize=10)
        ax.grid(axis='x',color=light)
        ax.set_axisbelow(True)
        for col,key,dy in ((orange,'power',-.15),(green,'alignment',.15)):
            vals=t[key].values*1.e6
            ax.barh(np.arange(3)+dy,vals,height=.22,color=col)
            for k,v in enumerate(vals):
                ax.text(v+np.sign(v)*.015*span,k+dy,f'{v:.1f}',ha='left' if v>=0 else 'right',va='center',fontsize=9,color=col)
    fig.text(.052,.039,'左图横轴为原机位编号。右图中，方向收益大于改色代价时，平均均方误差才会下降。对齐项为负表示改色背离原有残差。',color=soft,fontsize=11)
    fig.savefig(J/'dc.png',dpi=144,facecolor='white')
    plt.close(fig)
if __name__=='__main__':show()
