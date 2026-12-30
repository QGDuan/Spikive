"""Post-training measurements only. Compare four locked models, at native sensor crop, on both held sets."""
from reconstruct import *
import pandas as pd
M=U/'metrics';out=M/'native';out.mkdir(exist_ok=True)
plan=read(M/'train.json')
def measure(s,cfg):
    target=out/(s+'.json')
    if target.exists():return
    prefix=s[2:];p,cams=read_plan(prefix)
    test=cfg['held']+cfg['unused']
    assert set(test).isdisjoint(cfg['train']) and sorted(test+cfg['train'])==sorted(cams)
    paths={2000:X,3536:U/'fields',5500:U/'at5500',8000:U/'long'}
    assert all(set(read(r/prefix/'metrics.json')['train'])==set(cfg['train'])for t,r in paths.items()if t>2000)
    frames=calibrated(prefix,cams,p,test)
    rows=[]
    for t,r in paths.items():
        m=Scene(r/prefix/'sam2.ply')
        with torch.inference_mode():
            for v in test:
                small,rgb,c=frames[v]
                w,h=c['size']
                assert (w,h)==(rgb.shape[1],rgb.shape[0])
                pred,a=m.render(setting(c,3))
                d=metrics(pred,image(rgb.copy()),a)
                rows.append(dict(scene=s,ticks=t,split='held'if v in cfg['held']else'novel',view=v,w=w,h=h,
                       camera_file=c['file_sha'],**d))
        del m
    write(target,rows)
    print(s,len(test),min(x['w']for x in rows),max(x['w']for x in rows),flush=True)
def stats():
    data=pd.DataFrame(sum([read(out/(s+'.json'))for s in plan],[]))
    assert len(data)==4*160 and not data.duplicated(['scene','ticks','view']).any()
    assert len(data.groupby(['scene','view'])['camera_file'].nunique().unique())==1 and data.camera_file.nunique()==160
    data.to_csv(M/'native_views.csv',index=False,encoding='utf-8-sig')
    x=data.groupby(['split','scene','ticks'])[['psnr','ssim','mae','coverage']].mean().reset_index()
    by=x.merge(x.query('ticks==2000')[['split','scene','psnr','ssim']],on=['split','scene'],suffixes=('','_old'))
    by['improved']=(by.psnr>by.psnr_old).astype(int)
    by.to_csv(M/'native_scenes.csv',index=False,encoding='utf-8-sig')
    agg=by.groupby(['split','ticks']).agg(dict(scene='size',psnr='mean',ssim='mean',mae='mean',coverage='mean',improved='sum'))
    agg.to_csv(M/'native_total.csv',encoding='utf-8-sig')
    print(agg.round(4).to_string())
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.20)
    cv2.setNumThreads(1);torch.set_num_threads(1)
    for s,cfg in plan.items():
        while not (U/'long'/s[2:]/'metrics.json').is_file():time.sleep(5)
        measure(s,cfg);torch.cuda.empty_cache()
    stats()
