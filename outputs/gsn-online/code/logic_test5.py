"""Test finite policy fitting vs brute-force risk and native temporal semantics."""
import numpy as np
import torch
import ctypes as ct
from online import learn_loss, contacts
from pulse5 import compiled
import struct

def loss_test(dev):
    r=np.random.default_rng(1507)
    H=r.random((113,3,7,2)).astype('f4')
    H[0]=0.;H[1]=0.;H[1,1,2,1]=20
    f=learn_loss(torch.from_numpy(H.reshape(-1,42)).to(dev)).cpu().numpy()
    A=np.array([0,1,3]);B=np.array([0,1,25,40,53,67,80])
    for h,b in zip(H,f):
        risks=np.zeros((3,7))
        for lag in range(3):
            for v in range(7):
                keep=(A[:,None]<=A[lag])&(B[None,:]>=B[v])
                risks[lag,v]=np.where(keep,h[:,:,0],h[:,:,1]).sum()+lag+int(v!=0)
        w,local=np.unravel_index(risks.argmin(),risks.shape)
        remote=np.argmin(risks[w,2:]+np.array([0,0,-1,0,0]))+2
        assert b.tolist()==[A[w],B[local],B[remote]]
    assert list(f[0])==[0,0,53] and list(f[1])==[1,0,25]
    xt=torch.from_numpy(r.random((64,3)).astype('f4')).to(dev)
    g=contacts(xt,torch.ones((64,32),device=dev),1)
    assert g[0]==64 and g[1]==64*12 and len(g)==67+64*12
    assert np.all((g[67:]&4095)==4095)
def fire_test():
    # 0 -> 1 and 2 strong; 1 -> 3 weak; 2 -> 4 strong; 4 -> 3 weak;
    # 3 -> 5 strong. A delayed crossing must be allowed to retransmit.
    g=np.array([6,6,0,2,3,4,5,6,6,*[(i<<12)|w for i,w in
          [(1,4095),(2,4095),(3,2200),(4,4095),(5,4095),(3,2200)]]],'u4')
    model=np.zeros((3,6),'u1')
    state=np.zeros((6,6),'u4')
    ids=np.zeros(6,'i4');ends=ids.copy();stats=np.zeros(12,'u4')
    fun=compiled();seq=0
    def query():
        nonlocal seq
        seq+=1
        fun(g.ctypes.data,struct.pack('<II',6,0),model.ctypes.data,0,seq,0,7,
             state.ctypes.data,ids.ctypes.data,ends.ctypes.data,stats.ctypes.data)
        return ids[:ends[stats[0]-1]].tolist()
    assert query()==[0,1,2,4]
    model[0,3]=1;assert query()==[0,1,2,4,3,5] and stats[3]==1
    model[0,3]=0;assert query()==[0,1,2,4]
if __name__=='__main__':
    loss_test('cpu');fire_test()
    if torch.cuda.is_available():loss_test('cuda')
    print('OK: independent ERM, lag, re-emission and stale state')
