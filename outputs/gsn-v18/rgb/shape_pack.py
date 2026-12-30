"""Post hoc area and anisotropy decomposition. No new fitted parameters."""
from scale_pack import *
SHAPE=BASE/'shape'
ARMS=('area','shape','rgb_area','rgb_shape')
def components(sc,t,x):
    tag=ROOT/'models'/job(sc,t)
    rec=meta(tag);payload=tag.with_suffix('.zst').read_bytes()
    assert rec['payload']==sha(payload) and rec['feature']==sha(x[:,61:93]) and rec['optics']==sha(x[:,54:61])
    delta=decode(payload,len(x))
    assert sha(apply_scale(x,delta,'pure'))==rec['log_scale_hash']['pure']
    assert sha(apply_scale(x,delta,'rgb'))==rec['log_scale_hash']['rgb']
    p,r=delta[:2]
    a=(p[:,0:1]+p[:,1:2])*.5
    b=(p[:,0:1]-p[:,1:2])*.5
    iso=np.concatenate((a,a),axis=1)
    dev=np.concatenate((b,-b),axis=1)
    def dot(u,v):return (u*v).sum(1,keepdims=True)
    def project(s):
        same=dot(s,r)>=0
        return same*s*np.minimum(1.,np.sqrt(dot(r,r)/np.maximum(dot(s,s),1.e-28)))
    assert np.allclose(iso+dev,p,rtol=1.e-6,atol=1.e-9)
    assert np.max(abs(dot(iso,dev)))==0
    stats=dict(scene=sc,teacher=t,n=len(x),energy=float(dot(p,p).sum(dtype='f8')))
    for k,s in [('area',iso),('shape',dev)]:
        h=dot(s,r).ravel()
        stats[k+'_energy']=float(dot(s,s).sum(dtype='f8'))
        stats[k+'_alignment']=float(h.sum(dtype='f8'))
        stats[k+'_conflict']=int((h<0).sum())
        stats[k+'_agreement']=int((h>0).sum())
        assert np.min(dot(project(s),r))>=-1.e-12
    all_steps=(iso,dev,r+project(iso),r+project(dev))
    return {k:x[:,55:57]+step for k,step in zip(ARMS,all_steps)},stats
def read_shape(sc,t,x,arm):
    return components(sc,t,x)[0][arm]
def config():
    return dict(arms=list(ARMS),protocol='Post hoc geometry analysis. From sealed pure and RGB deltas only. Compare isotropic change, area-preserving shape change, and each projected onto the RGB improvement half-space on top of the RGB-only control.',
                base=sha((ROOT/'lock.json').read_bytes()),files={k:sha((BASE/k).read_bytes())for k in ('shape_pack.py','shape_test.py')})
def verify():
    scale_lock()
    lock=json.loads((SHAPE/'lock.json').read_text())
    assert config()==lock['config']
    return lock
