"""Sensitivity to the author's camera solution, aligned using training cameras only.
Reuse pixels byte-for-byte on Mip. On Train/Truck use the authors' independently undistorted JPEGs.
"""
from optics32 import *
from evaluate import frame,pd
D=N/'metrics/official'
scenes=['Train','Truck','bonsai','kitchen','room','bicycle','garden','stump']
def ready(s):
    if not (N/'accurate'/s/'metrics.json').is_file():return False
    a=read(L/'align'/s/'camera.json')
    if istt(s):return all(Path(a['cameras'][str(i)]['path']).exists()for i in a['held']+a['unused'])
    return (N/'metrics/calibrated'/s/'tested.json').exists()
def photos(s):
    a=read(L/'align'/s/'camera.json')
    m=read(N/'accurate'/s/'input.json')
    orig=prepare(s,False)[1]
    known=read(N/'metrics/calibrated'/s/'tested.json')
    assert set(orig)==set(a['held']+a['unused'])==set(m['held']+m['unused'])
    assert not set(a['fit_train'])&set(orig)
    assert not {d['raw_name']for d in m['cameras'].values()}&{d['raw_name']for d in orig.values()}
    for v in sorted(orig):
        o=orig[v];k=a['cameras'][str(v)];assert k['raw_name']==o['raw_name'] and not k['fit']
        if istt(s):
            raw=Path(k['path']).read_bytes()
            assert zlib.crc32(raw)==k['crc32']
            rgb=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)[:,:,::-1].copy()
            h,w=rgb.shape[:2];W,H=k['size']
            cam=dict(k,size=[w,h],K=[n*[w/W,h/H][i%2] for i,n in enumerate(k['K'])],file_sha=sha(raw))
        else:
            rgb,c=sensor(s,o,1920)
            assert sha(rgb)==known[str(v)]['rgb_sha']
            w,h=c['size'];cam=dict(c,R=k['R'],T=k['T'])
        assert np.allclose(cam['K'][2:],[w/2,h/2])
        yield v,(rgb,cam,dict(cam,R=o['R'],T=o['T']))
@torch.no_grad()
def measure(s):
    d=D/s;d.mkdir(parents=True,exist_ok=True)
    if (d/'views.json').is_file():return
    frames=dict(photos(s))
    test=CONFIG['d_'+s]['held']
    records=[]
    for k,p in [('v31',U/'long'),('fine',N/'fine'),('accurate',N/'accurate')]:
        m=Scene(p/s/'sam2.ply')
        for i,(rgb,c,w) in frames.items():
            for name,q in [('official_sim3',c),('registered',w)]:
                y,a=m.render(setting(q,3));st=frame(y,image(rgb),a)
                records.append(dict(scene=s,split='held'if i in test else'novel',view=i,stage=k,
                    group='TT'if istt(s)else'Mip',size=q['size'],pose=name,file=q['raw_name'],rgb_sha=sha(rgb),**st))
                if i==min(test)and name=='official_sim3':
                    Image.fromarray(pic(y)).save(d/(k+'.png'))
                    if k=='accurate':Image.fromarray(rgb).save(d/'photo.png')
        del m;torch.cuda.empty_cache()
    write(d/'views.json',records)
    print(s,len(frames),pd.DataFrame(records).query("split=='held'").groupby(['stage','pose']).psnr.mean().round(3).to_dict(),flush=True)
def complete():
    rows=pd.concat([pd.DataFrame(read(D/s/'views.json'))for s in scenes])
    assert rows.shape[0]==85*6 and not rows.duplicated(['view','scene','stage','pose']).any()
    q=rows.groupby(['group','scene','pose','split','stage']).agg({'psnr':'mean','ssim':'mean','grad_mae':'mean','view':'size'}).reset_index()
    assert (rows.groupby(['scene','view']).rgb_sha.nunique()==1).all()
    for s in scenes[2:]:
        ref=pd.DataFrame(read(N/'metrics/calibrated'/s/'views.json'))
        for k in ['v31','fine','accurate']:
            r=ref[ref.stage==k].sort_values('view')
            o=rows.query("scene==@s and stage==@k and pose=='registered'").sort_values('view')
            assert abs(r.psnr.values-o.psnr.values).max()<.002
    rows.to_csv(D/'paired.csv',index=False)
    q.to_csv(D/'scene.csv',index=False)
    a=q.groupby(['group','pose','split','stage']).agg({'psnr':'mean','ssim':'mean','scene':'size','view':'sum'})
    a.to_csv(D/'summary.csv')
    print(a.round(4))
if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.14)
    wait=scenes.copy()
    while wait:
        for s in wait.copy():
            if ready(s):
                measure(s);wait.remove(s)
        if '--follow'not in sys.argv:break
        if wait:time.sleep(6)
    if not wait:complete()
