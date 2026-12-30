"""Reconstruct a native V16 field and select its 3D Gaussians from one click or row ID."""
from data16 import *
from archive16 import restore
import run16, tempfile, argparse
from scipy.special import expit
from scipy.spatial.transform import Rotation
import dtu_scene
def select(s,t,view,x,y,out=None,seed=None):
    tag=job(s,t)
    input_digest=meta(Z/'archive'/tag)['meta']['ply_sha']
    method=json.loads((Z/'metrics/lock.json').read_text())['methods']['U16']
    with tempfile.TemporaryDirectory(dir=R/'tmp')as folder:
        d=Path(folder);cloud=d/'ply';(d/'stage').mkdir()
        restore(s,t,cloud)
        p=cloud/s/(t+'.ply');m=meta(p);h,a=ply(p)
        assert m['ply_sha']==input_digest
        if seed is None:
            camera=cameras(s)[1][view]
            if not (0<=x<camera[1] and 0<=y<camera[2]):raise ValueError(f'pixel outside frame {camera[1:3]}')
            axes=Rotation.from_quat(a[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(a[:,55:57].astype(float))[:,None,:]
            geo=(a[:,:3].copy(),axes,expit(a[:,54].astype(float)))
            ids,w,_=dtu_scene.render(dtu_scene.build(d),geo,camera,1,False)
            seed=int(ids[y,x]);weight=float(w[y,x]);query=dict(view=view,x=x,y=y,weight=weight)
        else:query=dict(gaussian_id=seed)
        if not 0<=seed<m['n']:raise ValueError('No observed Gaussian at this location')
        old=run16.R,run16.LIVE,os.environ['R']
        try:
            run16.R=d;run16.LIVE=cloud;os.environ['R']=str(d)
            rec=run16.build(s,t,'U16',{'U16':method},d,None)
            rec['interactive']=True
            arr,summary=run16.execute(d,rec,[{'seed':seed}],[])['U16']
        finally:
            run16.R,run16.LIVE,os.environ['R']=old
        sel=arr['ids'];trace=summary['rec'][0]
        assert sha(sel)==trace['sha'] and sel[0]==seed and np.unique(sel).size==len(sel)
        query.update(scene=s,teacher=t,version='U16',source=m['ply_sha'],feature=m['feature_sha'],**trace)
        if out:
            out=Path(out);out.mkdir(exist_ok=True,parents=True)
            stem=out/f'{tag}_{view}_{x}_{y}_{seed}'
            if any(stem.with_suffix(k).exists() for k in ('.ply','.json','.ids.npy')):raise FileExistsError(stem)
            with stem.with_suffix('.ply').open('xb') as f:
                f.write(re.sub(b'element vertex [0-9]+',b'element vertex '+str(len(sel)).encode(),h))
                a[sel].tofile(f)
            np.save(stem.with_suffix('.ids.npy'),sel,allow_pickle=False)
            stem.with_suffix('.json').write_text(json.dumps(query,indent=1))
        return query
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scene',choices=SCENES);cli.add_argument('teacher',choices=FIELDS)
    cli.add_argument('coords',nargs='*',type=int,help='camera id, x, y (original pixels)')
    cli.add_argument('--seed',type=int,help='direct V16 PLY row ID')
    cli.add_argument('--out',type=Path,default=Z/'selections')
    a=cli.parse_args()
    if (a.seed is None and len(a.coords)!=3) or (a.seed is not None and a.coords):
        cli.error('provide camera x y or --seed ID')
    print(json.dumps(select(a.scene,a.teacher,*(a.coords or [-1,-1,-1]),out=a.out,seed=a.seed),ensure_ascii=False,indent=1))
