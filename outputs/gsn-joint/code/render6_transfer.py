"""Fixed V6 observed decoder. Replace only its surface confidence bytes in RAM."""
import gc,sys,hashlib,json
from pathlib import Path
import numpy as np
from joint6 import Decoder,SCENES,digest,HERE
from eval6 import tasks
from teacher6 import Teacher6,SURFACE
from table6 import read,write
OUT=HERE/'render/transfer'
METHODS=['raw','calibrated','consensus']
def pack(t,arm):
    t.load_surface(SURFACE if arm=='raw'else SURFACE.parent/('surface_'+arm))
    u=np.sqrt((-np.expm1(-t.mass))*t.peak.clip(0,1))*t.photo.clip(0,1)
    return np.ascontiguousarray(np.rint(u.T*255),dtype='u1')
def capture():
    return {p.name:digest(p.read_bytes())for p in (HERE/'models').glob('*')if p.is_file()and (p.name.startswith('surface_')or p.suffix=='.bin')}
def replay(sc,saved):
    net=Decoder(sc,threads=4)
    queries=tasks(sc);seeds=[q['seed']for q in queries]
    ref=[q for q in saved if q['scene']==sc and q['method']=='observed']
    assert len(ref)==len(queries)
    t=Teacher6(sc)
    sets={};info=[];table={};hashes={}
    ptr=net.surface.ctypes.data
    signature={k:digest(x)for k,x in net.params.items()}
    for mode in METHODS:
        surface=pack(t,mode)
        assert surface.shape==net.surface.shape
        if mode=='raw':
            assert np.array_equal(net.surface,surface)
            orig=surface.copy()
        if mode=='calibrated':cal=surface.copy()
        if mode=='consensus':
            local=np.abs(surface.astype('i4')-cal.astype('i4'));changes=(local>0)
            delta=dict(scene=sc,n=net.n,entries=surface.size,raw_to_cal=int((cal!=orig).sum()),
                       raw_to_consensus=int((surface!=orig).sum()),cal_to_consensus=int(changes.sum()),
                       nodes_changed=int(changes.any(1).sum()),mean_abs_code=float(local.mean()),maximum=int(local.max()))
        np.copyto(net.surface,surface)
        assert ptr==net.surface.ctypes.data and digest(net.surface)==digest(surface)
        hashes[mode]=digest(surface)
        clicks=net.clicks(seeds,'observed')
        sets[mode]=clicks
        for x,trace,q,r in zip(clicks,net.trace,queries,ref):
            assert all(str(q[k])==r[k]for k in q)
            assert sum(trace[:,0])+1==len(x) and x[0]==q['seed']
            if mode=='raw':assert digest(x)==r['sha256'] and int(r['n'])==len(x)
        table[mode+'__ids']=np.concatenate(clicks)
        table[mode+'__offsets']=np.r_[0,np.cumsum([len(x)for x in clicks])]
    # Repeat raw with another thread count to reject state carryover.
    np.copyto(net.surface,orig)
    assert all(np.array_equal(x,y)for x,y in zip(net.clicks(seeds,'observed',threads=1),sets['raw']))
    assert all(digest(x)==signature[k]for k,x in net.params.items())
    for i,q in enumerate(queries):
        for old,new in [('raw','calibrated'),('raw','consensus'),('calibrated','consensus')]:
            a,b=sets[old][i],sets[new][i]
            common=len(np.intersect1d(a,b,assume_unique=True))
            info.append(dict(**q,before=old,after=new,n0=len(a),n1=len(b),lost=len(a)-common,gained=len(b)-common,
                             jaccard=common/(len(a)+len(b)-common),order_equal=bool(np.array_equal(a,b)),
                             before_sha=digest(a),after_sha=digest(b)))
    np.savez_compressed(OUT/f'sets/{sc}.npz',**table)
    print(sc,len(queries),'all raw hashes verified',delta,flush=True)
    return info,{**delta,**hashes}
def main():
    src=read(HERE/'metrics/ids6.csv')
    loaded=capture()
    assert len(loaded)>=12
    (OUT/'sets').mkdir(parents=True,exist_ok=True)
    rows=[];data=[]
    for scene in SCENES:
        info,delta=replay(scene,src);rows.extend(info);data.append(delta)
        gc.collect()
    assert len(rows)==402*3 and capture()==loaded
    write(OUT/'ids.csv',rows);write(OUT/'tables.csv',data)
    (OUT/'fixed_weights.json').write_text(json.dumps(loaded,indent=2))
if __name__=='__main__':main()
