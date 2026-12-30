"""Compute 2x2 footprint integration, same FOV and 512 output; never used for training."""
from evaluate import *
@torch.no_grad()
def one(s):
    dest=N/'metrics/integrated'/s;dest.mkdir(exist_ok=True,parents=True)
    if (dest/'views.json').is_file():return
    v=CONFIG['d_'+s];p,c=read_plan(s)
    views=v['held']+v['unused']
    rays=calibrated(s,c,p,views)
    rows=[]
    for k,root in [('v31',U/'long'),('fields',N/'fields'),('fine',N/'fine')]:
        m=Scene(root/s/'sam2.ply')
        for i,(rgb,_,_) in rays.items():
            cfg=dict(c[i],K=[2*f for f in c[i]['K']],size=[2*n for n in c[i]['size']])
            y,a=m.render(setting(cfg,3))
            avg=F.avg_pool2d(y.clamp(0.,1.),2)
            alpha=F.avg_pool2d(a.unsqueeze(0),2)[0]
            d=frame(avg,image(rgb),alpha)
            assert list(avg.shape[1:])==list(rgb.shape[:2])
            rows.append(dict(scene='d_'+s,stage=k,group=GROUPS['d_'+s]['group'],view=i,split='held'if i in v['held']else 'novel',**d))
            if i==min(v['held']):Image.fromarray(pic(avg)).save(dest/f'{i}_{k}.png')
        del m
    write(dest/'views.json',rows)
    print(s,pd.DataFrame(rows).query("split=='held'").groupby('stage',sort=False).psnr.mean().round(4).to_dict(),flush=True)
def summary():
    p=N/'metrics/integrated'
    df=pd.DataFrame(sum([read(f) for f in sorted(p.glob('*/views.json'))],[]))
    if not len(df):return
    df.to_csv(p/'all_views.csv',index=False)
    sm=df.groupby(['split','group','scene','stage'])[['psnr','ssim','grad_mae','coverage','holes']].mean().reset_index()
    sm.to_csv(p/'by_scene.csv',index=False)
    avg=sm.groupby(['split','group','stage'])[['psnr','ssim','grad_mae','coverage','holes']].mean()
    avg.to_csv(p/'summary.csv')
    print(avg.round(5),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--follow',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.12)
    w=SCENES.copy()
    while w:
        for s in w.copy():
            if not (N/'metrics/sensor'/s/'views.json').exists():continue
            one(s);torch.cuda.empty_cache();w.remove(s)
        if not args.follow:break
        if w:time.sleep(5)
    summary()

