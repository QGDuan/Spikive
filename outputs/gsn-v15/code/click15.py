"""Select one physical set of U15 Gaussians from a calibrated image pixel, no masks needed."""
from data15 import *
import argparse,tempfile,subprocess
from scipy.special import expit
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import dtu_scene
def select(sc,t,view,u,v,out):
    p=Z/f'ply/{sc}/{t}.ply';m=meta(p);h,a=ply(p)
    tag=job(sc,t)
    assert sha(p.read_bytes())==m['ply_sha']
    net=Z/'pulse/models'/(tag+'.npz')
    record=json.loads(net.with_suffix('.json').read_text())
    assert sha(net.read_bytes())==record['packed']and record['feature']==m['feature_sha'] and record['geometry']==m['geometry_sha']
    root,cam,*_=cameras(sc);viewcam=cam[view]
    if not(0<=u<viewcam[1] and 0<=v<viewcam[2]):raise ValueError(f'Pixel out of bounds {viewcam[1:3]}')
    n=len(a);x=a[:,:3].copy()
    with tempfile.TemporaryDirectory(dir=R/'tmp')as folder:
        d=Path(folder)
        axes=Rotation.from_quat(a[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(a[:,55:57].astype(float))[:,None,:]
        tri=(x,axes,expit(a[:,54].astype(float)))
        ids,w,_=dtu_scene.render(dtu_scene.build(d),tri,viewcam,1,False)
        seed=int(ids[v,u]);weight=float(w[v,u])
        if seed<0:raise ValueError('No observed Gaussian at the requested pixel.')
        adj=cKDTree(x).query(x,k=13,workers=3)[1].astype('<u4')
        keep=adj!=np.arange(n)[:,None]
        keep[:,-1]=keep[:,:-1].sum(1)<12
        g=adj[keep].reshape(n,12);assert (g!=np.arange(n)[:,None]).all()
        g.tofile(d/'adj');x.tofile(d/'xyz');a[:,61:93].tofile(d/'feature')
        with np.load(net)as z:
            z['codes'].tofile(d/'codes');z['gain'].tofile(d/'W')
            (d/'info.json').write_text(str(z['link']))
        query=json.loads(subprocess.check_output(['node',Z/'code/click15.cjs',d,str(seed)]))
        sel=np.fromfile(d/'ids',dtype='<i4')
    assert sha(sel)==query['checksum']and len(sel)==query['points'] and len(np.unique(sel))==len(sel)
    assert query['seed']==sel[0]==seed
    if out:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        name=f'{tag}_{view}_{u}_{v}'
        dest=out/(name+'.ply')
        for f in [dest,dest.with_suffix('.json'),dest.with_suffix('.ids.npy')]:
            if f.exists():raise FileExistsError(f)
        hdr=re.sub(b'element vertex [0-9]+',b'element vertex '+str(len(sel)).encode(),h)
        with dest.open('xb')as f:f.write(hdr);a[sel].tofile(f)
        np.save(dest.with_suffix('.ids.npy'),sel)
        query.update(scene=sc,teacher=t,source_sha=m['ply_sha'],feature_sha=m['feature_sha'],camera=view,x=u,y=v,visible_contribution=weight)
        dest.with_suffix('.json').write_text(json.dumps(query,indent=1))
        print(dest,len(sel),'selected,',len(query['ends']),'phases')
    return sel,query
if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument('scene',choices=SCENES);c.add_argument('teacher',choices=FIELDS)
    for i in ['camera','x','y']:c.add_argument(i,type=int)
    c.add_argument('--out',type=Path,default=Z/'selections')
    a=c.parse_args()
    ids,q=select(a.scene,a.teacher,a.camera,a.x,a.y,a.out)
    print(json.dumps(q,ensure_ascii=False,indent=1))
