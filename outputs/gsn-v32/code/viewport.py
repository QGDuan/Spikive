"""Downsample the same calibrated reference *after* rectification, not the previous 864-domain JPEG."""
from optics32 import *
from cameras32 import scale
from evaluate import frame,pd
from concurrent.futures import ThreadPoolExecutor
D=N/'metrics/viewport'
@torch.no_grad()
def one(s):
    d=D/s;d.mkdir(exist_ok=True,parents=True)
    if(d/'views.json').exists():return
    meta=read(N/'metrics/calibrated'/s/'tested.json')
    c=prepare(s,False)[1]
    def reference(i):
        rgb,r=sensor(s,c[i],1920)
        assert sha(rgb)==meta[str(i)]['rgb_sha']
        w,h=r['size'];sz=[512,round(h*512/w)]
        return cv2.resize(rgb,tuple(sz),interpolation=cv2.INTER_AREA),r,sz
    with ThreadPoolExecutor(3)as pool:targets=dict(zip(c,pool.map(reference,c)))
    records=[]
    for k,root in [('v31',U/'long'),('fields',N/'fields'),('fine',N/'fine'),('accurate',N/'accurate')]:
        m=Scene(root/s/'sam2.ply')
        for i,(img,r,sz)in targets.items():
            for factor in [1,2]:
                size=[n*factor for n in sz]
                K=scale(r['K'],r['size'],size)
                y,a=m.render(setting(dict(r,size=size,K=K),3))
                if factor>1:
                    y=F.avg_pool2d(y.clamp(0,1),factor)
                    a=F.avg_pool2d(a[None] if a.ndim==2 else a,factor)
                metrics=frame(y,image(img),a)
                records.append(dict(scene=s,view=i,stage=k,width=sz[0],height=sz[1],sampling=factor,
                     group='TT' if istt(s)else'Mip',split='held' if i in CONFIG['d_'+s]['held']else'novel',**metrics))
                if i==min(CONFIG['d_'+s]['held']):
                    Image.fromarray(pic(y)).save(d/f'{k}-{factor}.png')
                    if k=='v31'and factor==1:Image.fromarray(img).save(d/'sensor.png')
        del m;torch.cuda.empty_cache()
    write(d/'views.json',records)
    print(s,pd.DataFrame(records).query("split=='held' and sampling==2").groupby('stage').psnr.mean().round(3).to_dict(),flush=True)
def report():
    f=pd.DataFrame([r for s in SCENES for r in read(D/s/'views.json')])
    assert len(f)==128*8 and not f.duplicated(['scene','view','stage','sampling']).any()
    out=f.groupby(['split','group','scene','stage','sampling']).agg({'psnr':'mean','ssim':'mean','grad_mae':'mean','view':'size'}).reset_index()
    f.to_csv(D/'views.csv',index=False);out.to_csv(D/'by_scene.csv',index=False)
    total=pd.concat([out,out.assign(group='all')]).groupby(['split','group','stage','sampling']).agg({'psnr':'mean','ssim':'mean','grad_mae':'mean','view':'sum','scene':'size'}).reset_index()
    total.to_csv(D/'summary.csv',index=False)
    print(total.query("group=='all'and split=='held'").round(4))
if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.12)
    wait=SCENES.copy()
    while wait:
        for s in wait.copy():
            if (N/'metrics/calibrated'/s/'views.json').exists():
                one(s);wait.remove(s)
        if '--follow'not in sys.argv:break
        if wait:time.sleep(6)
    if not wait:report()
