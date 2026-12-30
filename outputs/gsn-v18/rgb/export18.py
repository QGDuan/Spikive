"""Export full native PLY plus the unmodified lineage and feature hashes."""
from pack18 import *
import tempfile,shutil,argparse
sys.path.insert(0,str(OLD.parents[1]/'gsn-v16/code'))
from archive16 import restore
def materialize(sc,t,src,out,arm,loaded=None):
    h,x=ply(src)
    y0,a,r=read_model(sc,t,h,x) if loaded is None else loaded
    log=r['results'][arm]
    assert meta(src)['ply_sha']==r['source'] and meta(src)['feature_sha']==r['feature_sha']
    dest=out/f'{job(sc,t)}_{arm}.ply'
    if any(dest.with_suffix(ext).exists()for ext in ('.ply','.json','.parent.npy')):raise FileExistsError(dest)
    if shutil.disk_usage(out).free<src.stat().st_size+20_000_000:raise OSError('insufficient free space')
    y=apply_delta(a,y0,arm)
    assert only_dc(y0,y) and invariant(x,y) and sha(y[:,61:93])==r['feature_sha']
    assert digest(h,y)==log['ply_sha'] and sha(y[:,:61])==log['geometry_sha']
    parent=np.load(src.with_suffix('.parent.npy'),allow_pickle=False)
    assert sha(parent)==r['parent_sha']
    info=meta(src)
    info.update(arm=arm,path=dest.name,reference_appearance=r['base_sha'],source_u16=r['source'],
                method_rgb=r['method'],ply_sha=log['ply_sha'],geometry_sha=log['geometry_sha'])
    with dest.open('xb') as f:
        f.write(h);y.tofile(f)
    np.save(dest.with_suffix('.parent.npy'),parent,allow_pickle=False)
    dest.with_suffix('.json').write_text(json.dumps(info,indent=1))
    assert sha(dest.read_bytes())==log['ply_sha']
    return dest,info

def export(sc,t,out,arm):
    check_lock()
    out=out.expanduser().resolve();out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
        restore(sc,t,Path(tmp))
        src=Path(tmp)/sc/(t+'.ply')
        return materialize(sc,t,src,out,arm)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=SCENES);p.add_argument('teacher',choices=FIELDS)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--arm',default='R18',choices=ARMS)
    a=p.parse_args()
    dest,meta_out=export(a.scene,a.teacher,a.out,a.arm)
    print(dest,meta_out['n'],meta_out['ply_sha'])
