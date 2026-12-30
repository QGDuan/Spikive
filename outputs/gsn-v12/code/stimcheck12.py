"""Record the identity of each training view before clearing regenerable raw grids."""
from spatial12 import *
import shutil,csv
def process(args):
    sc,t=args
    rows=[]
    for v in plan[sc]['train']:
        assert v not in plan[sc]['test']
        if t.startswith('sam'):
            with np.load(R/f'stim/{t}/{sc}/{v}.npz')as one,np.load(R/f'stim3/{t}/{sc}/{v}.npz')as tri:
                assert one['rgb']==tri['rgb']and one['encoder']==tri['encoder']
                assert np.array_equal(one['xy'],tri['xy'][::3])
                assert np.array_equal(one['quality'],tri['quality'].reshape(-1,3).max(1))
                a=one['signal']
                b=tri['signal'].reshape(len(a),3,*a.shape[1:])
                assert np.array_equal(a,b[np.arange(len(a)),tri['quality'].reshape(-1,3).argmax(1)])
                h=one['encoder'].item();shaRaw=one['rgb'].item()
                l=len(a);sig=sha(a);extra=sha(b)
        else:
            x=np.load(R/f'grids/{t}/{sc}/{v}.npy')
            h=sha(x);l=x.shape[1]*x.shape[2];sig='';extra=''
            with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:
                shaRaw=sha(np.asarray(im.convert('RGB')))
            assert ' '.join((t,sc,str(v),h,shaRaw))in(Z/f'logs/tokens_{t}.log').read_text()
        rows.append(dict(scene=sc,teacher=t,camera=v,raw=shaRaw,encoder=h,n=l,matched_sig=sig,three_responses=extra))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:
        jobs=pool.map(process,[(sc,t)for sc in plan for t in ('dinov3','radio','sam1','sam2')])
        r=[s for batch in jobs for s in batch]
    assert len(r)==480
    with (Z/'metrics/training_views.csv').open('w')as f:
        out=csv.DictWriter(f,fieldnames=list(r[0]));out.writeheader();out.writerows(r)
    print(len(r),'encoder samples verified')
