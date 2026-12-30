"""Independent scoring only. Read the untrained RGB source at up to 1360px wide.
V31, fields and fine share a physically identical principal ray and optical crop.
"""
from evaluate import *
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(N/'data'))
from high32 import _grid
import concurrent.futures
def original(s,v,c,cal):
    assert v in CONFIG['d_'+s]['held']+CONFIG['d_'+s]['unused']
    assert str(v) not in cal['train'] and c['name'] not in cal['train'].values()
    raw=Path(cal['root'])/c['name']
    a=cv2.imread(str(raw),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert a is not None and list(a.shape[1::-1])==cal['native'][1:3]
    x,y,K,sigma=_grid(tuple(cal['native']),tuple(cal['rect']),1360)
    if sigma>.1:a=cv2.GaussianBlur(a,(0,0),sigma)
    out=cv2.cvtColor(cv2.remap(a,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),cv2.COLOR_BGR2RGB)
    return out,dict(c,size=list(out.shape[1::-1]),K=list(K)),sha(raw.read_bytes())
@torch.no_grad()
def score_sensor(s):
    dest=N/'metrics'/'sensor'/s;dest.mkdir(exist_ok=True,parents=True)
    if (dest/'views.json').is_file():return
    cfg=CONFIG['d_'+s]
    p,cams=read_plan(s)
    cal=read(N/'data/calibration.json')[s]
    views=cfg['held']+cfg['unused'];t=time.monotonic()
    models={'v31':U/'long','fields':N/'fields','fine':N/'fine'}
    for k,root in models.items():
        assert not set(views)&set(read(root/s/'metrics.json')['train'])
    with concurrent.futures.ThreadPoolExecutor(3)as pool:
        ref=dict(zip(views,pool.map(lambda v:original(s,v,cams[v],cal),views)))
    rows=[];pick=min(cfg['held'])
    for k,root in models.items():
        m=Scene(root/s/'sam2.ply')
        for v,(arr,c,h) in ref.items():
            y,a=m.render(setting(c,3));g=image(arr)
            row=frame(y,g,a)
            rows.append(dict(scene='d_'+s,stage=k,group=GROUPS['d_'+s]['group'],view=v,split='held'if v in cfg['held']else 'novel',
                             w=c['size'][0],h=c['size'][1],source=h,**row))
            if v==pick or (len(cfg['unused']) and v==min(cfg['unused'])):
                if k=='v31':Image.fromarray(arr).save(dest/f'{v}_sensor.png')
                Image.fromarray(pic(y)).save(dest/f'{v}_{k}.png')
        del m
    write(dest/'views.json',rows)
    print(s,'held sensor PSNR',pd.DataFrame(rows).query("split=='held'").groupby('stage',sort=False).psnr.mean().round(3).to_dict(),round(time.monotonic()-t,2),flush=True)
def summarize():
    p=N/'metrics/sensor';rows=sum([read(f)for f in sorted(p.glob('*/views.json'))],[])
    if not rows:return
    d=pd.DataFrame(rows)
    col=['psnr','ssim','mae','coverage','grad_mae','holes']
    assert not d.duplicated(['scene','view','stage']).any()
    d.to_csv(p/'all_views.csv',index=False)
    q=d.groupby(['split','group','scene','stage']).agg({k:'mean'for k in col}|{'view':'size'}).reset_index()
    q.to_csv(p/'by_scene.csv',index=False)
    r=q.groupby(['split','group','stage']).agg({k:'mean'for k in col}|{'view':'sum','scene':'size'})
    r.to_csv(p/'summary.csv');print(r.round(4),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--follow',action='store_true');a.add_argument('--sum',action='store_true')
    args=a.parse_args()
    if not args.sum:
        torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.15)
        wait=list(SCENES)
        while wait:
            for s in wait.copy():
                if (N/'metrics/fine'/s/'views.json').is_file():
                    score_sensor(s);torch.cuda.empty_cache();wait.remove(s)
            if not args.follow:break
            if wait:time.sleep(5)
    summarize()

