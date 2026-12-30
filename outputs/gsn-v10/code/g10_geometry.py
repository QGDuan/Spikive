"""Read validated native safe geometry. Cache only the 13 channels needed by ID projection."""
from g10_common import *
from r10_pack import restore,field
PROPS=(0,1,2,6,7,8,*range(54,61))
def geometry(sc,t):
    filename=TMP/f'canonical_{sc}_{t}.npy';meta=W/f'proof/{sc}_{t}_canonical.json'
    if filename.exists() and meta.exists():
        x=np.load(filename)
        row=json.loads(meta.read_text())
        assert row['cache']==sha(x)
    else:
        wait(H/f'render/models/{sc}/{t}.json')
        h,a=restore(sc,'safe_'+t)
        assert sha(a[:,61:93])==sha(field(sc,t,len(a)))
        x=a[:,PROPS].copy()
        row=dict(scene=sc,teacher=t,feature=sha(a[:,61:93]),geometry=sha(a[:,:61]),cache=sha(x))
        proof(sc,t+'_canonical',row)
        tmp=filename.with_suffix(f'.{os.getpid()}.part')
        with tmp.open('wb')as f:np.save(f,x)
        tmp.replace(filename)
    out=np.zeros((len(x),61),'f4')
    out[:,PROPS]=x
    return out,row

def legacy(sc,t):
    """Cache the archive geometric subset once per teacher, check against a saved row digest."""
    p=TMP/f'v8_{sc}_{t}.npy'
    sig=W/f'proof/{sc}_{t}_legacy.json'
    if p.exists() and sig.exists():
        a=np.load(p)
        assert sha(a)==json.loads(sig.read_text())['geometry']
    else:
        _,raw=E.restore(sc,t)
        a=raw[:,PROPS].copy()
        obj=dict(scene=sc,teacher=t,geometry=sha(a))
        tmp=sig.with_suffix(f'.{os.getpid()}.part')
        tmp.write_text(json.dumps(obj,indent=2));tmp.replace(sig)
        tmp=p.with_suffix(f'.{os.getpid()}.part')
        with tmp.open('wb')as f:np.save(f,a)
        tmp.replace(p)
    x=np.zeros((len(a),61),'f4')
    x[:,PROPS]=a
    return x
