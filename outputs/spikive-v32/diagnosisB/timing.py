"""Five-node causal subgraph embedded in a valid 16-outdegree lattice.
Existence example for a temporal countereffect, not a learned or scored scene."""
from pathlib import Path
from hashlib import sha256
import ctypes as ct,json
import numpy as np
R=Path(__file__).resolve().parents[1]
binary=R/'code/event32.so'
assert sha256(binary.read_bytes()).hexdigest()==json.loads((R/'lockB.json').read_bytes())['files']['code/event32.so']
solve=ct.CDLL(str(binary)).solve32
solve.argtypes=3*[ct.c_int]+4*[ct.c_void_p]+3*[ct.c_float]+6*[ct.c_void_p]
solve.restype=ct.c_int
def run(inhibit):
    # s->A, s->C, C->A, C->D, A->E, D->E. All others have negligible strength.
    n=17;S,A,C,D,E=range(5)
    arcs=[(S,A),(S,C),(C,A),(C,D),(A,E),(D,E)]
    dst=np.asarray([[j for j in range(n)if j!=i]for i in range(n)],'i4')
    W=np.full(dst.shape,1.e-7,'f4')
    for u,v in arcs:W[u,dst[u]==v]=.45
    b=np.full(n,-2.,'f4')
    b[[S,A,C,D,E]]=[0.,-.20-(.13 if inhibit else 0.),-.20,-.20,-.39]
    release=np.full(n,.80,'f4')
    ids=np.empty(n,'i4');ticks=np.empty(n,'i4');history=np.empty(n,'u1');st=np.zeros(2,'i4')
    seen=np.zeros(n,'u1');blocked=seen.copy()
    ptr=lambda x:x.ctypes.data
    p=solve(n,16,S,*map(ptr,(dst,W,b,release)),1.,.5,0.,*map(ptr,(ids,ticks,history,st,seen,blocked)))
    names='SACDE';events=[(names[j],int(k))for j,k in zip(ids[:p],ticks[:p])]
    assert events==([('S',0),('C',1),('A',2),('D',2),('E',3)]if inhibit else[('S',0),('A',1),('C',1),('D',2)])
    return events
print('Original',run(False))
print('Only A receives -0.13',run(True))

