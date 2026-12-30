"""Independently render recovered native and source fields on all 49 cameras."""
import tempfile
from cold20 import setup_one,native,export_arrays
from eval20 import D,setup,base,live_render,load_views,u8,image_metrics,dump,sha
from directional import from_ply,torch
import json,numpy as np,pandas as pd
import plots20
from plots20 import plt
from pathlib import Path

@torch.no_grad()
def main():
    s,t='scan97','sam1'
    out=D/'native'
    info=json.loads((out/'scan97_sam1.json').read_text())
    measured=pd.read_csv(out/'held.csv')
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(2650*2**20/torch.cuda.get_device_properties(0).total_memory)
    with tempfile.TemporaryDirectory()as td:
        b,root=setup_one(s,t,td)
        h,x,ix=native(s,t,b,root)
        dest=Path(td)/'final'
        r=export_arrays(s,t,'Native30',dest,h,x,ix,root)
        assert r['ply_sha']==info['export']['ply_sha']
        m=from_ply(dest/s/(t+'.ply'),3)
        d19,_=base(s,t)
        assert torch.equal(m._semantic,d19._semantic[torch.tensor(ix.copy(),device='cuda').long()])
        rows=[];examples={}
        for held in [False,True]:
            d=load_views(s,held)
            for v in d.held if held else d.train:
                split='held' if held else ('optimized' if v in info['train'] else 'other_train')
                gt=d.gt[v]
                if held:examples[v]=[u8(gt)]
                for name,step,model in [('D19',0,d19),('Native30',30000,m)]:
                    o=live_render(d.cam[v],model,d.pipe,d.bg)
                    pred=o['render'].clamp(0,1)
                    a=o['rend_alpha']
                    z=image_metrics(pred,gt,a,d.window)
                    rgb=u8(pred)
                    rows.append(dict(arm=name,view=v,split=split,**z,image=sha(rgb)))
                    if held:
                        ref=measured[(measured.view==v)&(measured.step==step)].iloc[0]
                        assert max(abs(ref[k]-z[k])for k in ('psnr','ssim','alpha','coverage'))<1.e-5
                        examples[v].append(rgb)
                        if name=='Native30':examples[v].append(u8(a.expand(3,-1,-1)))
            del d
        assert len(rows)==98 and len(examples)==6
        dump(out/'all_cameras.csv',rows)
        df=pd.DataFrame(rows)
        r=df.groupby(['split','arm'])[['psnr','ssim','alpha','coverage']].mean().reset_index()
        assert df[df.arm=='D19'].groupby('split').size().to_dict()==dict(optimized=15,other_train=28,held=6)
        r.to_csv(out/'all_means.csv',index=False,encoding='utf-8-sig')
        print(r.to_string(index=False))
        fig,axes=plt.subplots(6,4,figsize=(14,16.4))
        fig.subplots_adjust(left=.072,right=.982,bottom=.038,top=.932,hspace=.06,wspace=.04)
        fig.text(.033,.978,'scan97 · 六个历史留出视图的真实整帧重渲染',fontsize=18,fontweight='bold',va='top')
        for ax,txt in zip(axes[0],['相机照片','D19 起点','原生增密 30,000 步','原生末态合成不透明度']):
            ax.set_title(txt,pad=10,fontsize=13)
        for i,(v,batch) in enumerate(examples.items()):
            for j,(ax,img)in enumerate(zip(axes[i],batch)):
                ax.set_xticks([]);ax.set_yticks([])
                ax.imshow(img)
                if j==0:ax.set_ylabel('机位 '+str(v),rotation=0,ha='right',va='center',labelpad=8)
                if j in (1,2):
                    psnr=df[(df.arm==('D19'if j==1 else'Native30'))&(df.view==v)].psnr.iloc[0]
                    ax.text(.03,.04,f'{psnr:.2f} dB',fontsize=10,color='white',transform=ax.transAxes,bbox=dict(facecolor='black',alpha=.57,edgecolor='none',pad=2))
        fig.text(.033,.012,'均从冷档恢复真实三维模型后重新渲染。最右列越亮代表不透明度越高。机位照片没有参与本次原生续训，历史起点可能见过。',fontsize=11,color='#526676')
        fig.savefig(out/'samples.webp',dpi=128,pil_kwargs={'lossless':True,'method':4})
        plt.close(fig)
if __name__=='__main__':main()

