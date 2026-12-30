"""Independent planar quadrature for opacity mass, centroid and covariance. CPU only."""
from train16 import moments
from figures16 import *
import math,torch
def quadrature(a):
    aa=torch.tensor([a],dtype=torch.float64)
    l,r,dx,dy,kx,ky,_=[float(x)for x in moments(aa)]
    k=.8
    b=2*a/(2*k+math.sqrt((2*k)**2-2*k*math.exp(-(.6/k)**2)*a))
    x=np.linspace(-8,8,801)[None,:];y=x.T
    step=x[0,1]-x[0,0]
    rows=[];curves={}
    def raw(cx,sx,sy,peak):
        return peak*np.exp(-.5*(((x-cx)/sx)**2+(y/sy)**2))
    vals={'U14':(raw(0,1,1,a),0*x),'LegacySplit':(raw(-.6,k,1,b),raw(.6,k,1,b)),
          'Split16':(raw(dx,kx,ky,l),raw(dy,kx,ky,r))}
    for stage,(ca,cb) in vals.items():
        for cut in [0.,1/255]:
            A=np.where(ca>=cut,ca,0);B=np.where(cb>=cut,cb,0)
            z=A+B-A*B
            mass=z.sum()
            mu=np.sum(x*z)/mass;mu_y=np.sum(y*z)/mass
            vx=np.sum((x-mu)**2*z)/mass;vy=np.sum((y-mu_y)**2*z)/mass
            normalized=mass*step**2/(2*np.pi*a)
            if cut==0 and stage=='Split16':
                assert max(abs(normalized-1),abs(mu),abs(mu_y),abs(vx-1),abs(vy-1))<1.e-10
            rows.append(dict(parent_alpha=a,stage=stage,cut=cut,mass_over_2pi_a=normalized,
                             mean_x=mu,mean_y=mu_y,var_x=vx,var_y=vy,peak=float(z[400,400]),
                             rms_error=float(np.sqrt(np.sum((z-vals['U14'][0])**2)/np.sum(vals['U14'][0]**2)))))
            if not cut:curves[stage]=z[400].copy()
        if stage=='Split16':curves.update(left=ca[400].copy(),right=cb[400].copy(),x=x[0])
    return rows,curves
def main():
    table=[];samples={}
    for a in (.05,.10,.15,.25,.35,.45,.5):
        rows,values=quadrature(a);table.extend(rows);samples[a]=values
    dump(M/'quadrature.csv',table)
    fig,label,axes,pic=page(1610,1040)
    label(46,53,'同一表面点分裂后，光线实际遇到什么？',27)
    label(46,108,'沿高斯切向取截面，以母点的标准差为距离单位。下方用完整二维积分检验分裂前后的形状。',16,TEXT)
    for j,a in enumerate([.15,.45]):
        x=samples[a]['x']
        ax=axes(112+j*780,208,630,305)
        for key,c,ls,title in [('U14',INK,'-','原母点'),('LegacySplit',WARM,'--','旧对称分裂'),('Split16',ACCENT,'-.','新非对称分裂'),('right','#7B92AA',':','单独新增子点')]:
            ax.plot(x,samples[a][key],lw=2.4,color=c,ls=ls,label=title)
        ax.set_xlim(-3.1,3.1);ax.set_ylim(0,1.18*a)
        ax.set_title(f'母点峰值 α = {a}',fontsize=16,loc='left',pad=12)
        ax.legend(frameon=False,loc='upper right',fontsize=10)
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.16)
        ax.set_xlabel('切向距离 / σ',fontsize=13);ax.set_ylabel('合成 α',fontsize=13)
    label(46,621,'未截断二维积分    /    新分裂同时约束总量、质心和两个方向的方差',19)
    columns=['峰值 α','分裂方式','总量比','质心偏移','切向方差','横向方差','相对形状误差']
    xs=[123,331,583,795,1014,1235,1452]
    for i,head in enumerate(columns):label(xs[i],679,head,14,TEXT,'center')
    for i,row in enumerate(r for r in table if r['parent_alpha']in(.15,.45)and r['cut']==0 and r['stage']!='U14'):
        new=row['stage']=='Split16';c=ACCENT if new else WARM
        vals=[f"{row['parent_alpha']:.2f}",'新非对称'if new else '旧对称',f"{row['mass_over_2pi_a']:.6f}",
              f"{abs(row['mean_x']):.6f}",f"{row['var_x']:.6f}",f"{row['var_y']:.6f}",f"{100*row['rms_error']:.3f}%"]
        for x,v in zip(xs,vals):label(x,730+51*i,v,16,c,'center')
    label(46,954,'相对形状误差为合成 α 相对母点的二维 L2 误差。图中用连续平面计算，光栅化会另受投影、像素滤波、截断及遮挡次序影响。',14,TEXT)
    label(46,994,'这项检验只说明局部成像扰动如何变化。真实相机的分辨率、PSNR 与 SSIM 见逐景复核。',14,TEXT)
    fig.savefig(D/'optics.png',dpi=100);plt.close(fig)
    print('MOMENTS',len(table),'tests passed')
if __name__=='__main__':main()
