"""Shared utilities. No archive donor labels or inherited graph."""
import csv,os,sys,time,json,hashlib,struct,gc,io,ctypes as ct,tempfile
from pathlib import Path
import numpy as np
import export8 as E,base8 as b,eval6 as ev,fast8
import torch
from table6 import read,write
H=Path(__file__).resolve().parents[1]
W=H/'models/general10';ROOT=H/'general10';MET=H/'metrics'
TMP=Path('/dev/shm/gsn10/general')
GRID=Path('/dev/shm/gsn10/render/grids')
T=E.ARMS[1:];SC=E.SCENES
GROUPS={'room_lounge':('room','lounge'),**{s:(s,)for s in SC if s not in ('room','lounge')}}
ENV={s:g for g,k in GROUPS.items()for s in k}
assert b.TMP.resolve()==TMP
def sha(x):return hashlib.sha256(x if isinstance(x,bytes)else np.ascontiguousarray(x)).hexdigest()
def save_npz(path,**kwargs):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.tmp').open('wb')as f:np.savez(f,**kwargs)
    path.with_suffix('.tmp').replace(path)
def wait(path):
    for j in range(1200):
        if path.is_file():return
        time.sleep(1.)
    raise TimeoutError(path)
def proof(sc,which,row):
    path=W/'proof';path.mkdir(exist_ok=True,parents=True)
    (path/f'{sc}_{which}.json').write_text(json.dumps(row,indent=2))
