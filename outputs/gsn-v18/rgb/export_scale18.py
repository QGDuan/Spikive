"""Export a log-scale intervention on sealed R18 colors. Preserve source models."""
from export18 import *
import scale_pack as sp
import shape_pack as sh
def intervention(sc,t,out,arm):
    if arm in sh.ARMS:sh.verify()
    else:sp.scale_lock()
    out=out.expanduser().resolve();out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
        root=Path(tmp);restore(sc,t,root)
        src=root/sc/(t+'.ply')
        h,x=ply(src)
        info=meta(src);base,a,r=read_model(sc,t,h,x)
        y=apply_delta(a,base)
        assert digest(h,y)==r['results']['R18']['ply_sha']
        y[:,55:57]=sh.read_shape(sc,t,x,arm) if arm in sh.ARMS else sp.read_scale(sc,t,x,arm)
        assert all(np.array_equal(y[:,i:j].view('u4'),base[:,i:j].view('u4'))for i,j in [(0,6),(9,55),(57,110)])
        parent=np.load(src.with_suffix('.parent.npy'),allow_pickle=False)
        assert sha(parent)==r['parent_sha'] and sha(y[:,61:93])==r['feature_sha']
        dest=out/f'{job(sc,t)}_R18_{arm}.ply'
        if any(dest.with_suffix(ext).exists()for ext in ('.ply','.json','.parent.npy')):raise FileExistsError(dest)
        if shutil.disk_usage(out).free<src.stat().st_size+20_000_000:raise OSError('insufficient free space')
        info.update(arm='R18',path=dest.name,reference_appearance=r['results']['R18']['ply_sha'],source_u16=r['source'],
                    method_rgb=r['method'],scale_arm=arm,ply_sha=digest(h,y),geometry_sha=sha(y[:,:61]))
        with dest.open('xb') as f:
            f.write(h);y.tofile(f)
        np.save(dest.with_suffix('.parent.npy'),parent,allow_pickle=False)
        dest.with_suffix('.json').write_text(json.dumps(info,indent=1))
        assert sha(dest.read_bytes())==info['ply_sha']
        return dest,info
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=SCENES);p.add_argument('teacher',choices=FIELDS)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--arm',required=True,choices=sp.INTERVENTIONS+sh.ARMS)
    a=p.parse_args()
    dest,meta_out=intervention(a.scene,a.teacher,a.out,a.arm)
    print(dest,meta_out['n'],meta_out['ply_sha'])
