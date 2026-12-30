"""Recover V10 native camera rays. Does not use polygons. Assert frozen hashes."""
from g10 import *
from g10_geometry import geometry

def audit(sc,t):
    x,meta=geometry(sc,t)
    seed=get_seeds(sc,t,'safe')
    assert ((seed>=-1)&(seed<len(x))).all()
    ref=next(r for r in ev.read_csv(b.MET/'delivery8_audit.csv')if r['method']==t and r['scene']==sc and r['geometry']=='teacher')
    assert len(seed)==len(ev.tasks(sc))
    row=dict(scene=sc,teacher=t,n=len(seed),feature=meta['feature'],geometry=meta['geometry'],seeds=sha(seed),base=ref['seed_sha'])
    proof(sc,t+'_safeseeds',row)
    print(sc,t,len(seed),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:] or SC:
        for t in T:audit(s,t)
