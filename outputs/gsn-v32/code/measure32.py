"""Measure at the matched sensor calibration. The same camera and RGB target are used for all methods."""
from evaluate import *
from optics32 import sensor,prepare,verified,istt
import concurrent.futures
M=N/'metrics'
@torch.no_grad()
def measure(s):
    d=M/'calibrated'/s;d.mkdir(exist_ok=True,parents=True)
    if (d/'views.json').exists():return
    p,c=prepare(s,False);cfg=CONFIG['d_'+s];test=cfg['held']+cfg['unused']
    assert sorted(test)==sorted(c)
    source=read(N/'accurate'/s/'input.json')
    assert not set(test)&set(source['train'])
    hashes=set(k['file_sha']for k in source['cameras'].values())
    rows=[];t=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        frames=dict(zip(test,pool.map(lambda i:sensor(s,c[i],1920),test)))
    assert not hashes.intersection(b['file_sha']for _,b in frames.values())
    picks=[min(cfg['held'])]+([min(cfg['unused'])]if cfg['unused']else[])
    for k,root in [('v31',U/'long'),('fields',N/'fields'),('fine',N/'fine'),('accurate',N/'accurate')]:
        m=Scene(root/s/'sam2.ply')
        for i,(rgb,f)in frames.items():
            y,a=m.render(setting(f,3))
            stats=frame(y,image(rgb),a)
            rows.append(dict(scene='d_'+s,group=GROUPS['d_'+s]['group'],stage=k,view=i,split='held'if i in cfg['held']else 'novel',
               resolution=f["size"],camera_type=f['model'],source=f['source'],extrinsic=f['extrinsic'],file_sha=f['file_sha'],rgb_sha=f['rgb_sha'],**stats))
            if i in picks:
                if k=='v31':Image.fromarray(rgb).save(d/f'{i}_sensor.png')
                Image.fromarray(pic(y)).save(d/f'{i}_{k}.png')
        del m;torch.cuda.empty_cache()
    write(d/'tested.json',{i:b for i,(_,b)in frames.items()})
    write(d/'views.json',rows)
    print('matched',s,pd.DataFrame(rows).query("split=='held'").groupby('stage',sort=False).psnr.mean().round(4).to_dict(),round(time.monotonic()-t,1),flush=True)
@torch.no_grad()
def small(s):
    target=M/'accurate'/s/'integrated.json'
    if target.exists():return
    cfg=CONFIG['d_'+s];p,c=read_plan(s)
    frames=calibrated(s,c,p,cfg['held']+cfg['unused'])
    m=Scene(N/'accurate'/s/'sam2.ply')
    rows=[]
    for i,(rgb,_,_) in frames.items():
        cfg2=dict(c[i],K=[2*f for f in c[i]['K']],size=[2*n for n in c[i]['size']])
        y,a=m.render(setting(cfg2,3))
        stats=frame(F.avg_pool2d(y.clamp(0,1),2),image(rgb),F.avg_pool2d(a[None],2)[0])
        rows.append(dict(scene='d_'+s,group=GROUPS['d_'+s]['group'],stage='accurate',view=i,split='held'if i in cfg['held']else 'novel',**stats))
    write(target,rows)
def summary():
    rows=sum([read(p)for p in sorted((M/'calibrated').glob('*/views.json'))],[])
    if not rows:return
    df=pd.DataFrame(rows)
    df.to_csv(M/'calibrated/all_views.csv',index=False)
    a=df.groupby(['split','group','scene','stage']).agg({'psnr':'mean','ssim':'mean','grad_mae':'mean','view':'size','holes':'mean','coverage':'mean'}).reset_index()
    a.to_csv(M/'calibrated/by_scene.csv',index=False)
    avg=pd.concat([a,a.assign(group='all')]).groupby(['split','group','stage']).agg({'scene':'size','view':'sum','psnr':'mean','ssim':'mean','grad_mae':'mean','coverage':'mean'})
    avg.to_csv(M/'calibrated/summary.csv')
    print(avg.round(5),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--follow',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.17)
    w=SCENES.copy()
    while w:
        for s in w.copy():
            if not (N/'accurate'/s/'metrics.json').exists():continue
            score(s,'accurate');torch.cuda.empty_cache()
            measure(s);torch.cuda.empty_cache()
            small(s);torch.cuda.empty_cache()
            w.remove(s)
        if not args.follow:break
        if w:time.sleep(5)
    summary();totals('accurate')

