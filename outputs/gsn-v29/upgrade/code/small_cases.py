"""Predeclared in this script as post-hoc failure illustrations. Preserve all successes and failures in the score tables."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from figures import *
from compare import torch,SimpleNamespace,from_ply,camera,render,configure,load,hd
configure()
E=Z/'extended'
views=pd.read_csv(E/'eval/views.csv').query("method=='Adaptive' and source==0 and inside==1")
details=pd.read_csv(M/'compare_views.csv').query("checkpoint=='long' and scale=='small'")
cams=load(E/'judge/cameras.json')
pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
bg=torch.zeros(3,device='cuda')
fig=plt.figure(figsize=(12,8.6))
desc(fig,.032,.953,'小物体越界，来源有何不同',19,True)
desc(fig,.032,.90,'事后诊断选取 3 个失败帧。青色是独立 SAM2 参考，橙色是三维选区，FP 为同一机位误选的像素数。',11,False,muted)
for j,t in enumerate(['源点击','2,000 步','8,000 步  ·  固定原 ID','8,000 步  ·  重新点击']):
    desc(fig,.145+.236*j,.836,t,12,True,ink,'center')
with torch.inference_mode():
    for i,(s,q,v,method) in enumerate([('d_Barn',5,49,'Adaptive'),('d_garden',2,31,'W14'),('d_Catepillar',1,56,'W14')]):
        cc={a['view']:a for a in cams[s]}
        def rgb(v):
            ar=np.asarray(Image.open(cc[v]['source']).convert('RGB'));assert hd(ar)==cc[v]['rgb_sha'];return ar
        y=.59-i*.25
        p=views.query('scene==@s and q==@q and view==@v').iloc[0]
        d=details.query('scene==@s and q==@q and view==@v and method==@method').set_index('mode')
        a=rgb(v)
        with np.load(E/f'eval/references/{s}_{v}.npz')as refs:
            ref=next(b for b in refs[f'{p.tx}_{p.ty}']if hd(b)==p.ref_sha)
        gt=np.unpackbits(ref,count=a.shape[0]*a.shape[1]).reshape(a.shape[:2]).astype(bool)
        ax=put(fig,.031,y,.228,.21,rgb(p.src))
        for c,w in [('#151515',3.5),('#ffe059',1.8)]:
            ax.scatter(p.x,p.y,s=70,edgecolors=c,facecolors='none',lw=w)
        desc(fig,.145,y-.012,('V29'if method=='Adaptive'else method)+'   ·   '+p['name'],11,True,ink,'center')
        n=load(U/'long'/s[2:]/'sam2.json')['n']
        col=torch.zeros((n,3),device='cuda')
        with np.load(U/f'matched/long/{s}_sam2_{method}.npz')as mem:
            for j,(root,f) in enumerate([(Path((_sp_data + '/gsn-v26/sam2')),'original'),(U/'long','original'),(U/'long','picked')],1):
                m=from_ply(root/s[2:]/'sam2.ply',3)
                col[:,0]=torch.as_tensor(np.unpackbits(mem[f][q],count=n),device='cuda')
                pred=(render(camera(cc[v]),m,pipe,bg,override_color=col)['render'][0]>=.5).cpu().numpy()
                fp=(pred&~gt).sum();row=d.loc['repick'if j==3 else'fixed']
                assert fp==(row.old_fp if j==1 else row.fp)
                if j>1:assert hd(np.packbits(pred))==row.pred
                ax=put(fig,.031+j*.236,y,.228,.21,a)
                ar=np.zeros((*gt.shape,4));ar[pred]=[1.,.51,.02,.72];ax.imshow(ar)
                ax.contour(gt.astype(float),levels=[.5],colors=['#00fff2'],linewidths=1.2)
                desc(fig,.145+j*.236,y-.012,f'FP   {fp:,}',11,True,muted,'center')
                del m
save(fig,'small-errors')
