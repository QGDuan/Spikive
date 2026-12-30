"""Physical and feature-selective conductances on the current compact graph."""
import os
from pathlib import Path
import numpy as np
import scipy.sparse as sp
tmp=Path(os.environ.get("SELF12_ROOT","/dev/shm/gsn12/self12"))
def affinity(data,λ,d,γ,c):
    i,j=data['i'],data['j']
    F,C=data['F'],data['C']
    T=float(data['T'])
    # intrinsic coarse metric
    a,b=F[i],F[j];u=1.-np.einsum('ij,ij->i',a,b)
    dc=C[i]-C[j];v=np.einsum('ij,ij->i',dc,dc)
    w=(data['v0']*γ+data['v1']*(1.-γ))**d
    tau=max(.01,1-T)
    w*=np.exp(np.clip(-λ*u/tau-c*v,-23.,0.))
    A=sp.csr_matrix((w,(i,j)),shape=(len(F),len(F)))
    return A
