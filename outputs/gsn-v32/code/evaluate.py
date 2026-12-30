"""Re-render genuine held cameras at scored and native resolutions. No test rays or images used in fitting."""
from surface import *
import pandas as pd
def frame(y,g,a):
    d=metrics(y,g,a)
    x=y.clamp(0,1)
    def grad(z):
        return torch.stack([z[:,1:,1:]-z[:,:-1,1:],z[:,1:,1:]-z[:,1:,:-1]])
    d.update(grad_mae=float((grad(x)-grad(g)).abs().mean()),holes=float((a<.05).float().mean()))
    return d
@torch.no_grad()
def score(s,stage):
    path=N/stage/s
    dest=N/'metrics'/stage/s
    if (dest/'views.json').exists():return
    dest.mkdir(exist_ok=True,parents=True)
    cfg=CONFIG['d_'+s];p,cams=read_plan(s)
    indices=cfg['held']+cfg['unused']
    specs=read(path/'metrics.json')
    assert not set(indices)&set(specs['train']) and specs['cameras']=='v31'
    frames=calibrated(s,cams,p,indices)
    rows=[];imgs={}
    for order,root in enumerate((U/'long',N/stage)):
        m=Scene(root/s/'sam2.ply')
        for v in indices:
            small,big,bcam=frames[v]
            for res,(rgb,c) in enumerate(((small,cams[v]),(big,bcam))):
                y,a=m.render(setting(c,3))
                key=(v,res)
                g=image(rgb.copy())
                stat=frame(y,g,a)
                if order==0:
                    imgs[key]=(stat,pic(y))
                else:
                    b,r=imgs.pop(key)
                    row=dict(scene='d_'+s,stage=stage,group=GROUPS['d_'+s]['group'],view=v,split='held'if v in cfg['held']else 'novel',res='native'if res else'512',w=c['size'][0],h=c['size'][1],**{'v31_'+k:x for k,x in b.items()},**stat)
                    rows.append(row)
                    if res==0 or v==min(cfg['held']):
                        Image.fromarray(np.concatenate((rgb,r,pic(y)),axis=1)).save(dest/f'{v}_{res}.png')
        del m
    write(dest/'views.json',rows)
    for batch in ('held','novel'):
        a=pd.DataFrame(rows).query('split==@batch and res=="512"')
        if len(a):print(stage,s,batch,len(a),a[['v31_psnr','psnr','v31_ssim','ssim','v31_holes','holes']].mean().round(4).tolist(),flush=True)
def totals(stage):
    p=N/'metrics'/stage
    d=pd.DataFrame(sum([read(k)for k in sorted(p.glob('*/views.json'))],[]))
    if not len(d):return
    assert not d.duplicated(['scene','view','res']).any()
    d.to_csv(p/'all_views.csv',index=False)
    col=['v31_psnr','psnr','v31_ssim','ssim','v31_coverage','coverage','v31_grad_mae','grad_mae','v31_holes','holes']
    for k in ('psnr','ssim','grad_mae','holes','coverage'):
        d['gain_'+k]=d[k]-d['v31_'+k]
        col.append('gain_'+k)
    q=d.groupby(['res','split','group','scene']).agg({k:'mean'for k in col}|{'view':'size'}).reset_index()
    q.to_csv(p/'by_scene.csv',index=False)
    q['psnr_up']=q.gain_psnr>0;q['ssim_up']=q.gain_ssim>0
    out=q.groupby(['res','split','group']).agg({k:'mean'for k in col}|{'scene':'size','view':'sum','psnr_up':'sum','ssim_up':'sum'})
    out.to_csv(p/'summary.csv')
    print(out[['view','scene','v31_psnr','psnr','v31_ssim','ssim','psnr_up','ssim_up']].round(4).to_string(),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage')
    a.add_argument('--scenes',nargs='+',default=SCENES,choices=SCENES)
    a.add_argument('--follow',action='store_true')
    a.add_argument('--sum',action='store_true')
    args=a.parse_args()
    if not args.sum:
        cv2.setNumThreads(1);torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.16)
        wait=list(args.scenes)
        while wait:
            for s in list(wait):
                if (N/args.stage/s/'metrics.json').exists():
                    score(s,args.stage);wait.remove(s);torch.cuda.empty_cache()
            if not args.follow:break
            if wait:time.sleep(3)
    totals(args.stage)
