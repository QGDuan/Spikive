"""CPU-only checks of persisted evidence and comparability after temporary data are removed."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
PRIOR=HERE.parents[1]
K=2048
def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a) if isinstance(a,np.ndarray)else a).hexdigest()
def read(f):
    return json.loads(f.with_suffix('.json').read_text())
def pack(f):
    rec=read(f)
    f=f.with_suffix('.npz')
    assert sha(f.read_bytes())==rec['packed'],f
    for key,digest in rec['files'].items():
        assert sha((HERE/key).read_bytes())==digest,key
    with np.load(f)as data:
        arrays={k:data[k]for k in data}
    assert rec['arrays']=={k:sha(v)for k,v in arrays.items()}
    return rec,arrays

def one(s,t):
    tag=s+'_'+t
    old=PRIOR/'gsn-v16/compact/spread'/tag
    bias=PRIOR/'gsn-v17/bias/models'/tag
    proof,stats=read(old),read(bias)
    assert (proof['scene'],proof['teacher'])==(s,t)==(stats['scene'],stats['teacher'])
    assert stats['source']==proof
    rec,new=pack(HERE/'models'/tag)
    same,fixed=pack(HERE/'fixed'/tag)
    assert rec['scene']==same['scene']==s and rec['teacher']==same['teacher']==t
    assert rec['source']==same['source']==proof['src']
    with np.load(old.with_suffix('.npz'))as data:
        z0=data['codes'];w0=data['gain']
    z=new['codes'];w=new['gain'];base=new['spread'];B=new['bias17'];scale=new['scale']
    assert rec['old_idx']==same['idx']==sha(z0)==proof['idx']
    assert same['contacts']==proof['contacts'] and same['energy']==proof['energy']
    assert rec['old_W']==same['spread']==sha(w0)==proof['W']
    assert rec['delta']==sha(B)
    assert same['delta']==stats['delta']==sha(np.load(bias.with_suffix('.npz'))['bias17'])
    assert rec['W']==sha(w) and rec['spread']==sha(base)
    assert sha(z)==rec['idx'] and z.shape==z0.shape and len(z)==rec['n']
    assert z.dtype==np.uint16 and z.max()<K and np.array_equal(z==0,z0==0)
    assert B.dtype==np.int8 and B.shape==(K,K) and not B.diagonal().any()
    assert np.count_nonzero(z!=z0)==rec['moved']
    h=rec['history'];explained=np.array([u['explained']for u in h])
    assert (np.diff(explained)>=-1.e-5).all() and explained[-1]>explained[0]
    for codes,arr,raw,info in [(z,new,base,rec),(z0,fixed,w0,same)]:
        m=np.bincount(codes,minlength=K);m[0]=0
        assert np.count_nonzero(m)==info['active'] and m.sum()==info['valid']
        assert arr['scale'].shape==(K,4) and arr['scale'].dtype==np.float32
        assert np.isfinite(arr['scale']).all() and ((arr['scale']>=0)&(arr['scale']<=1)).all()
        assert not arr['scale'][m==0].any()
        for mat in [raw,arr['gain']]:
            assert mat.dtype==np.uint8 and mat.shape==(K,K)
            assert np.array_equal(mat.diagonal(),255*(m>0))
            assert not (mat[m==0,:].any() or mat[:,m==0].any())
        assert (arr['gain']>=raw).all()
        assert np.count_nonzero(arr['gain']!=raw)==info['changes']
    m=np.bincount(z,minlength=K);m[0]=0
    assert not (B[m==0,:].any() or B[:,m==0].any())
    valid=np.count_nonzero(z)
    gain=w.astype(np.int16)-base
    # Count source/receiver pairs crossing a midrange direct address contact.
    # This is not a prediction of actual spikes, whose gate also depends on prior and current.
    cross=(base<128)&(w>=128)
    mass=float(m@(cross.astype('f')@m))/valid**2
    return dict(scene=s,teacher=t,n=len(z),valid=valid,moved=rec['moved'],active=rec['active'],
                objective_change=float(explained[-1]-explained[0]),last_moves=h[-2]['moves'],
                w_changed=rec['changes'],w_fixed=same['changes'],beta=rec['correction'],
                beta_fixed=same['correction'],raw_gain=float(gain.mean()/255),
                raised=int(cross.sum()),raised_mass=mass,
                risk_change=rec['lift_risk_reduction'],peak_MiB=rec['peak_mib'],
                feature=proof['src'][0]['feature'],old_codes=proof['idx'],codes=sha(z),
                spread=sha(base),gain=sha(w),bias17=sha(B),fixed=fixed_sha(same))
def fixed_sha(info):
    return info['arrays']['gain']
def main(save):
    rows=[one(s,t)for s in 'scan97 scan24 room bonsai lounge horse garden truck'.split()
          for t in ('sam1','sam2','dinov3','radio')]
    for key in ('feature','old_codes','codes','spread','gain','bias17','fixed'):
        assert len(set(r[key]for r in rows))==32,key
    f=HERE/'audit.csv'
    if save:
        with f.open('x',newline='')as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    else:
        with f.open()as h:
            recorded=list(csv.DictReader(h))
        assert len(recorded)==len(rows)
        for x,y in zip(recorded,rows):
            for k,v in y.items():
                if isinstance(v,float):assert abs(float(x[k])-v)<1.e-8
                else:assert x[k]==str(v)
    print('Verified inputs, weights, B, and comparison matrices on 32 branches.')
    print({k:sum(r[k]for r in rows)for k in ('n','valid','moved','last_moves','w_changed','w_fixed','raised')})
    for key in ('beta','beta_fixed','risk_change','objective_change','peak_MiB'):
        x=np.array([r[key]for r in rows])
        print(key, np.round([x.min(),x.mean(),x.max()],8))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    main(p.parse_args().save)
