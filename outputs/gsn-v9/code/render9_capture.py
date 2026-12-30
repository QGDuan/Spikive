"""Make a temporary independent copy of the scene-local train-only projections."""
import os,time,sys,shutil,hashlib
from pathlib import Path
import numpy as np
from grid7 import plan,TMP
from render6_apply import digest
from table6 import write
from render9_train import ROOT,TEACHERS
assert TMP==Path('/dev/shm/gsn9/render')
folder=TMP/'local';folder.mkdir(exist_ok=True)
items=[]
for sc in plan:
  for t in TEACHERS:
    key=sc+'_'+t
    src=Path('/dev/shm/gsn9/general/features')/(key+'.npy')
    p=ROOT/f'models/general9/local/{key}.npz'
    for _ in range(240):
        if src.exists()and p.exists():break
        time.sleep(1.)
    a=np.load(src)
    assert len(a.shape)==2 and a.shape[1]==32 and a.dtype==np.float32 and np.isfinite(a).all()
    q=folder/src.name
    shutil.copyfile(src,q)
    assert np.array_equal(a,np.load(q))
    items.append(dict(scene=sc,teacher=t,n=len(a),sha=digest(a),unseen=int(np.sum(~np.any(a!=0,axis=1))),basis=hashlib.sha256(p.read_bytes()).hexdigest()))
write(ROOT/'metrics/render9_local.csv',items)
print('all',len(items),flush=True)
