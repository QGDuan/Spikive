"""Redirect V12's historical single-model operators to the independently regenerated field."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys
assert sys.w14_isolated
K=Path(os.environ['K'])
if sys.argv[1]=='heat':
    import self12_train as t,self12_geom as geom,self12_pool as pool
    # Geometry reads the original view plan. The reader below uses the local PLY root.
    t.root=K/'tree'/'gsn-v12'
    parent=t.root.parent/'gsn-v11'
    parent.mkdir(exist_ok=True,parents=True)
    (parent/'ply').symlink_to(K/'ply',target_is_directory=True)
    scenes='horse garden room truck lounge bonsai scan97 scan24'.split()
    with ProcessPoolExecutor(4) as p:list(p.map(geom.project,scenes))
    with ProcessPoolExecutor(5) as p:list(p.map(t.train,[(s,'sam2',{'A':t.variants['A']}) for s in scenes]))
    with ProcessPoolExecutor(4) as p:list(p.map(pool.pool,[(s,'sam2','A',64) for s in scenes]))
elif sys.argv[1]=='spatial':
    import spatial12 as sp,groups12 as group
    sp.Z=group.Z=K
    with ProcessPoolExecutor(7) as p:list(p.map(sp.work,[(s,['sam2']) for s in sp.plan]))
    for kind in ('spatial','native'):
        with ProcessPoolExecutor(5) as p:list(p.map(group.run,[(s,'sam2',kind) for s in sp.plan]))
else:raise ValueError(sys.argv)
