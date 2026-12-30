"""Export one exact native PLY or the pair of R18 PLY + learned color head."""
from dc19 import *
from heads19 import netpath,head_lock,HEADS
from export18 import restore
from render19 import render_with_head,single_head
import tempfile,shutil,io,argparse
def check():
    prev.check_lock()
    for name,main,fn in [('dc','D19',lock_dc),('heads','R19',head_lock)]:
        obj=json.loads((ROOT19/f'lock_{name}.json').read_text())
        assert obj['main']==main and obj['files']==fn()
def bundle(s,t):
    path,h,x,y,r=read19(s,t)
    dc=dcpath(s,t);net=netpath(s,t)
    d=meta(dc);n=meta(net)
    assert n['scene']==d['scene']==s and n['teacher']==d['teacher']==t
    assert d['base_sha']==n['base_sha']==digest(h,y)
    for key in ['feature_sha','parent_sha','n','source','train']:
        assert r[key]==n[key]==d[key]
    parent=np.load(path.with_suffix('.parent.npy'),allow_pickle=False)
    assert sha(parent)==d['parent_sha']
    dbytes=dc.with_suffix('.zst').read_bytes();weights=net.with_suffix('.npz').read_bytes()
    assert sha(dbytes)==d['payload_sha'] and sha(weights)==n['payload_sha']
    return SimpleNamespace(scene=s,teacher=t,path=path,h=h,x=x,base=y,ref=d,updates=decode(dbytes,len(x)),weights=weights,parent=parent)
def materialize(b,out,arm):
    assert arm in [*HEADS,*DC_ARMS,'R18']
    dest=out/(job(b.scene,b.teacher)+'_'+arm+'.ply')
    if any(dest.with_suffix(ext).exists() for ext in ('.ply','.json','.npz','.parent.npy')):
        raise FileExistsError(dest)
    if shutil.disk_usage(out).free<b.path.stat().st_size+25_000_000:
        raise OSError('insufficient space')
    z=apply_dc(b.base,b.updates,arm) if arm in DC_ARMS else b.base
    expected=b.ref['results'][arm]['ply_sha'] if arm in DC_ARMS else b.ref['base_sha']
    assert digest(b.h,z)==expected and prev.invariant(b.x,z) and prev.only_dc(b.base,z)
    meta_out=meta(b.path)
    meta_out.update(path=dest.name,arm=arm,ply_sha=expected,geometry_sha=sha(z[:,:61]),source_u16=b.ref['source'],
        reference_r18=b.ref['base_sha'],native_colors=arm if arm in DC_ARMS else 'R18')
    if arm in HEADS:
        buf=io.BytesIO()
        with np.load(io.BytesIO(b.weights),allow_pickle=False) as f:
            np.savez(buf,**{k:f[k]for k in f.files if k.startswith(arm+'/')})
        data=buf.getvalue()
        write(dest.with_suffix('.npz'),data)
        meta_out.update(color_head=dest.with_suffix('.npz').name,head_sha=sha(data),head_input=HEADS[arm])
    with dest.open('xb') as f:
        f.write(b.h);z.tofile(f)
    np.save(dest.with_suffix('.parent.npy'),b.parent,allow_pickle=False)
    write(dest.with_suffix('.json'),json.dumps(meta_out,indent=1).encode())
    assert sha(dest.read_bytes())==expected
    return dest,meta_out
def load_native(path):
    record=meta(path)
    assert sha(path.read_bytes())==record['ply_sha']
    m=from_ply(path,3)
    arm=record['arm'];head=None
    if arm in HEADS:
        blob=path.with_suffix('.npz').read_bytes()
        assert sha(blob)==record['head_sha']
        head=single_head(blob,arm)
    return m,head,arm
@torch.no_grad()
def export(s,t,out,arm='R19',view_id=None):
    check()
    out=out.expanduser().resolve();out.mkdir(exist_ok=True,parents=True)
    import common19
    with tempfile.TemporaryDirectory(dir=R/'tmp')as td:
        prev_root=common19.DATA
        try:
            common19.DATA=Path(td)
            restore(s,t,Path(td))
            dest,info=materialize(bundle(s,t),out,arm)
        finally:
            common19.DATA=prev_root
    if view_id is not None:
        png=dest.with_name(dest.stem+'_'+str(view_id)+'.png')
        if png.exists():raise FileExistsError(png)
        driver=init19()
        m,head,_=load_native(dest)
        root,inp,*_=cameras(s)
        cam=mkcam(root,inp[view_id])
        pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
        bg=torch.zeros(3,device='cuda')
        if head is None:
            y=render(cam,m,pipe,bg)['render'].clamp(0,1)
        else:
            y,_=render_with_head(cam,m,pipe,bg,head,arm)
        with png.open('xb')as f: Image.fromarray((y*255).round().byte().permute(1,2,0).cpu().numpy()).save(f,format='PNG')
        print(png)
    return dest,info
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=SCENES);p.add_argument('teacher',choices=FIELDS)
    p.add_argument('--arm',choices=['R18',*DC_ARMS,*HEADS],default='R19')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--view',type=int)
    a=p.parse_args()
    dest,info=export(a.scene,a.teacher,a.out,a.arm,a.view)
    print(dest,info['ply_sha'],info.get('color_head','native'))
