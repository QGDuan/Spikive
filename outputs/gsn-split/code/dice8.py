"""Blocked sparse to dense products limited to the requested columns.
Only used for training mask overlap. No downstream click in this module."""
import numpy as np
import torch
from scipy import sparse
class Gram:
 def __init__(self,A,chosen,good):
  self.row=np.where(chosen)[0];self.col=np.where(good)[0]
  self.col=np.union1d(self.col,np.where(~np.asarray(A.sum(0)).reshape(-1).astype(bool))[0])
  a=A[:,self.row];b=A[:,self.col]
  self.ix=np.full(A.shape[1],-1);self.ix[self.row]=np.arange(len(self.row))
  self.iy=np.full(A.shape[1],-1);self.iy[self.col]=np.arange(len(self.col))
  torch.backends.cuda.matmul.allow_tf32=False
  torch.cuda.set_per_process_memory_fraction((1250*2**20)/torch.cuda.get_device_properties(0).total_memory)
  out=torch.zeros((a.shape[1],b.shape[1]),device='cuda')
  for k in range(0,A.shape[0],2048):
   lhs=torch.from_numpy(a[k:k+2048].toarray()).cuda();rhs=torch.from_numpy(b[k:k+2048].toarray()).cuda()
   out.addmm_(lhs.T,rhs)
   del lhs,rhs
  self.value=out.cpu().numpy()
  del out
  torch.cuda.empty_cache()
 def __getitem__(self,ij):
  a,b=ij
  x=self.ix[a];y=self.iy[b]
  assert x.min()>=0 and y.min()>=0
  return self.value[x,y]
