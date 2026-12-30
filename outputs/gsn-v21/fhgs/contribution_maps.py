"""After all fitting, re-render actual RGB and the top ten families' optical shares.

No image masks are used. Only the final archived model of this one teacher.
"""
from pathlib import Path
import argparse,gc
import numpy as np
import pandas as pd
import torch
from plots21 import plt,mpl,ink,muted
from fit20 import setup,live_render,load_views
from frames21 import model,visible
from native_archive import S,T,R,load
from native_frames import u8
from budget_archive import OUT,load as constrained
from export21 import original

CACHE=R/'presentation'
ARMS=['D19','Protected15','Budget15','Protected30','Budget30']
TITLES=['D19 起点','仅身份 15k','加约束 15k','仅身份 30k','加约束 30k']

def project(arm,d):
    if arm=='D19':
        _,x,_=original(S,T)
        ids=np.arange(len(x))
    elif arm.startswith('Budget'):
        _,x,ids=constrained(arm)
    else:
        _,x,ids=load(arm)
    n=189704
    m=model(x)
    uid=torch.tensor(ids,device='cuda').long()
    weights=np.sum([visible(m,d,v,uid,n).cpu().numpy().astype('f8')for v in d.held],axis=0)
    indices=np.argsort(-weights)[:10]
    active=np.isin(ids,indices)
    color=torch.tensor(active,device='cuda',dtype=torch.float32)[:,None].expand(-1,3).contiguous()
    images={}
    alpha_sum=top_sum=0.
    with torch.no_grad():
        for v in d.held:
            out=live_render(d.cam[v],m,d.pipe,d.bg,override_color=color)
            w=out['render'][0]
            a=out['rend_alpha'][0]
            assert (w>=0).all() and (w<=a+2e-6).all()
            alpha_sum+=float(a.sum())
            top_sum+=float(w.sum())
            images[f'{v}_mass']=u8(w[None])[...,0]
            images[f'{v}_photo']=u8(d.gt[v])
            y=live_render(d.cam[v],m,d.pipe,d.bg)['render']
            images[f'{v}_rgb']=u8(y)
    ratio=top_sum/alpha_sum
    assert abs(ratio-weights[indices].sum()/weights.sum())<5.e-5
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE/f'{arm}.npz',views=d.held,ids=indices,share=ratio,**images)
    print(arm,indices.tolist(),ratio,flush=True)

def plot(prefix=False):
    active=ARMS[:3] if prefix else ARMS
    tag='interim_' if prefix else ''
    q=pd.read_csv(OUT/('interim_comparison.csv' if prefix else 'paired_comparison.csv'))
    frames=pd.read_csv(OUT.parent/'native/all_frames.csv')
    rows=[frames]+[pd.read_csv(OUT/a/'frames.csv') for a in active if a.startswith('Budget')]
    frames=pd.concat(rows,ignore_index=True)
    views=sorted(frames[frames.split=='held'].view.unique())
    assert len(views)==6
    agg=[]
    for name in ['mass','rgb']:
        fig,axes=plt.subplots(6,len(active)+1,figsize=(14 if prefix else 18,16.2))
        fig.subplots_adjust(left=.056,right=.979,top=.904,bottom=.084,wspace=.034,hspace=.045)
        if name=='mass':
            title='前十个来源承担了多少射线贡献'
            caption='按每个场在同一组 6 个留出机位的光学贡献排序，分别选取该场前十个 UID。百分比为其占全场贡献的比例。'
        else:
            title='每次原生训练更新后限制家族光学贡献'
            caption='同一教师、起点、机位、训练步数和原生重置。数字为整帧 PSNR。添加约束的一列不恢复旧位置、颜色或形状。'
        fig.text(.025,.971,title+'  ·  scan97 SAM1',fontsize=21,weight='bold',va='top')
        fig.text(.026,.942,caption,fontsize=12,color=muted,va='top')
        for j,arm in enumerate(active):
            with np.load(CACHE/f'{arm}.npz') as z:
                assert list(z['views'])==views
                top10=float(z['share'])
                expected=float(q[q.arm==arm].iloc[0].top10)
                assert abs(top10-expected)<5.e-5
                if name=='mass':
                    agg.append(dict(arm=arm,share=top10,adjoint=expected,
                                    **{f'uid_{i+1}':int(k)for i,k in enumerate(z['ids'])}))
                label=TITLES[j]+(f' · {top10:.2%}' if name=='mass' else '')
                axes[0,j+1].set_title(label,fontsize=13.5,weight='bold',pad=8)
                for i,v in enumerate(views):
                    if j==0:
                        axes[i,0].imshow(z[f'{v}_photo'])
                        axes[i,0].set_ylabel('机位 '+str(v),ha='right',va='center',rotation=0,labelpad=4)
                    ax=axes[i,j+1]
                    if name=='mass':
                        im=ax.imshow(z[f'{v}_mass']/255.,cmap='magma',vmin=0,vmax=1)
                    else:
                        ax.imshow(z[f'{v}_rgb'])
                        value=frames[(frames.arm==arm)&(frames.view==v)].iloc[0].psnr
                        ax.text(.026,.03,f'{value:.2f} dB',color='white',transform=ax.transAxes,
                                fontsize=10,bbox=dict(facecolor=ink,alpha=.82,edgecolor='none',pad=2))
        axes[0,0].set_title('相机照片',fontsize=13.5,weight='bold',pad=8)
        for ax in axes.flat:
            ax.set_xticks([]);ax.set_yticks([])
        if name=='mass':
            cax=fig.add_axes([.61,.045,.365,.014])
            cb=fig.colorbar(im,cax=cax,orientation='horizontal')
            cb.ax.tick_params(labelsize=10,pad=3)
            fig.text(.026,.044,'颜色为像素中前十个来源的合成权重之和。按实际深度次序和透明度渲染。',fontsize=10,color=muted)
        else:
            fig.text(.026,.045,'全部机位均在本次训练集之外。历史建图阶段可能见过这些画面。',fontsize=10,color=muted)
        fig.savefig(OUT/f'{tag}{name}.webp',dpi=104,pil_kwargs={'lossless':True,'method':4})
        plt.close(fig)
    pd.DataFrame(agg).to_csv(OUT/f'{tag}dominant_uids.csv',index=False,encoding='utf-8-sig')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--render',nargs='+',choices=ARMS)
    p.add_argument('--plot',action='store_true')
    p.add_argument('--prefix',action='store_true')
    a=p.parse_args()
    if a.render:
        driver=setup()
        d=load_views(S,True)
        for arm in a.render:
            project(arm,d)
            gc.collect()
    if a.plot:plot(a.prefix)
