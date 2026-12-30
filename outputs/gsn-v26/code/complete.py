"""Conditional harmonic extension on a masked-out set of *3D addresses*.
All length scales are computed from each frozen cloud. No images or annotation files.
"""
from paths import *
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit
def rowdot(a,b):return np.einsum('ij,ij->i',a,b)
def geometry(x,f,g,valid,scale):
 # V24's kernel, exactly the same scale estimator and 7th-neighbour bandwidth.
 d=x-x[g[:,6]];r=np.sqrt(np.maximum(rowdot(d,d),1e-15))
 def conduct(i,j):
  dx=x[i]-x[j];df=f[i]-f[j]
  return np.exp(-np.minimum(.5*(rowdot(dx,dx)/(1.e-14+r[i]*r[j])+3*rowdot(df,df)/scale),18.)).astype('f8')
 # Symmetric physical contacts, no image masks. A is only used during fitting.
 ii=np.flatnonzero(valid).astype('i4')
 ii=np.repeat(ii,12); jj=g[valid].ravel();ok=valid[jj]
 ii=ii[ok];jj=jj[ok]
 val=np.empty(len(ii),'f8')
 for lo in range(0,len(ii),65536):
  sl=slice(lo,lo+65536);val[sl]=conduct(ii[sl],jj[sl])
 A=csr_matrix((val,(ii,jj)),shape=(len(x),len(x)));A=A+A.T
 return A,conduct
def complete(x,f,g,c,A,conduct,valid):
 # Trusted labels are the other cells' own 3D addresses. Class zero stays reserved.
 accepted=c>0;anchor=np.flatnonzero(accepted);u=np.flatnonzero(valid&~accepted)
 assert not np.any(accepted&~valid)
 if not len(u):return c.copy(),c.copy(),dict(missing=0)
 # No reference to object identity. The Euclidean variant is a controlled ablation.
 near=cKDTree(x[anchor]).query(x[u],k=12,workers=1)[1];near=anchor[near]
 xyz=c.copy();xyz[u]=c[near[:,0]]
 C=A[u][:,u]; boundary=A[u][:,anchor]
 k,l=connected_components(C,directed=False)
 isolated=np.bincount(l,weights=np.diff(boundary.indptr),minlength=k)==0
 # Boundary distribution on each ungrounded island. The only nonlocal computation
 # is a kernel vote over twelve nearest observed addresses. It does NOT add 12
 # new long edges during decoding. Give it the conductance of one local link.
 row=np.flatnonzero(isolated[l]);z=near[row]
 val=conduct(np.repeat(u[row],12),z.ravel()).reshape(len(row),12)
 val/=val.sum(1,keepdims=True)
 deg=C.sum(1).A1
 val*=np.where(deg[row]>0,deg[row]/np.maximum(1,np.diff(C.indptr)[row]),1.)[:,None]
 i,j=boundary.nonzero()
 B=coo_matrix((np.r_[boundary.data,val.ravel()],(np.r_[i,np.repeat(row,12)],np.r_[c[anchor[j]],c[z.ravel()]])),shape=(len(u),2048)).tocsr()
 H=diags(deg+B.sum(1).A1)-C
 # Solve the Dirichlet problem by block. Avoid dense global matrices for disconnected scenes.
 y=c.copy();prob=np.zeros(len(u));err=0;resid=0
 order=np.argsort(l,kind='stable');cuts=np.r_[0,np.cumsum(np.bincount(l))]
 for a,b in zip(cuts[:-1],cuts[1:]):
  ix=order[a:b];Q=B[ix];cls=np.unique(Q.indices)
  assert len(cls)>0 and cls.min()>0
  if len(cls)==1:
   y[u[ix]]=cls[0];prob[ix]=1.;continue
  L=H[ix][:,ix].tocsc();D=Q[:,cls].toarray()
  P=splu(L).solve(D)
  resid=max(resid,float(np.max(np.abs(L@P-D))))
  err=max(err,float(np.max(np.abs(P.sum(1)-1.))))
  assert P.min()>-1.e-6 and err<1.e-5 and resid<1.e-6
  best=np.argmax(P,1)
  y[u[ix]]=cls[best];prob[ix]=P[np.arange(len(ix)),best]
 assert np.array_equal(y>0,valid) and np.array_equal(c[accepted],y[accepted])
 return y,xyz,dict(missing=len(u),ungrounded=len(row),islands=int(isolated.sum()),mean_max=float(prob.mean()),simplex_err=err,residual=resid,vs_nearest=int(np.count_nonzero(y!=xyz)))
def multiscale(A,c,W,N):
 # Expected escape of a soft set with independent endpoint membership.
 # Keep diagonal mass, as two distinct Gaussians may share an address.
 p=coo_matrix(A);D=csr_matrix((p.data,(c[p.row],c[p.col])),shape=W.shape)
 D.eliminate_zeros();deg=D.sum(1).A1
 def cost(w):
  mass=w@deg
  cut=(w*((D@(1.-w).T).T)).sum(1)
  denom=mass*(1.-mass/deg.sum())
  return np.divide(cut,denom,out=np.zeros_like(cut),where=denom>1.e-12)
 short,long=W.astype('f8')/255.,N.astype('f8')/255.
 a,b=cost(short),cost(long)
 # Minimize (1-r)^2 J_short + r^2 J_long on [0,1]. No tunable temperature.
 r=np.divide(a,a+b,out=np.zeros_like(a),where=a+b>1.e-12).clip(0,1)
 y=np.rint((short*(1.-r[:,None])+long*r[:,None])*255).clip(0,255).astype('u1')
 assert not y[0].any() and not y[:,0].any() and np.all(np.diag(y)[1:]==255)
 return y,r
def solve(pair):
 s,t=pair;tag=f'{s}_{t}';start=time.monotonic()
 native='--native' in sys.argv;root=M/('native' if native else 'refit');x,f,_,meta=inputs(s,t)
 n=len(x);g=np.fromfile(root/'adj'/(t if native else '')/f'{s}.adj','<u4').reshape(n,12)
 rec=read(root/f'links/{tag}.json')
 assert rec['feature']==sha(f) and rec['xyz']==sha(x) and rec['adj']==sha(g)
 with np.load(root/f'links/{tag}.npz',allow_pickle=False) as z:c,W,N=z['codes'],z['F24'],z['Wide24']
 assert rec['codes']==sha(c) and rec['F24']==sha(W) and rec['Wide24']==sha(N)
 valid=rowdot(f,f)>.5
 h=next(r for r in read(root/'pool.json' if native else R/'ref24/metrics/pool.json') if r['scene']==s and r['teacher']==t)
 A,conduct=geometry(x,f,g,valid,h['scale'])
 y,xyz,audit=complete(x,f,g,c,A,conduct,valid)
 Y,r=multiscale(A,y,W,N)
 info=dict(scene=s,teacher=t,n=n,observed=int(valid.sum()),assigned=int((y>0).sum()),**audit,
           width_mean=float(r[y[valid]].mean()),feature=sha(f),xyz=sha(x),adj=sha(g),codes=sha(y),
           Addr25=sha(xyz),F25=sha(Y),scale=sha(r),sec=time.monotonic()-start)
 out=M/('own' if native else 'links');out.mkdir(exist_ok=True)
 np.savez_compressed(out/f'{tag}.npz',codes=y,Addr25=xyz,F25=Y,scale=r)
 write(out/f'{tag}.json',info)
 print(tag,audit,flush=True)
 return info
if __name__=='__main__':
 with ProcessPoolExecutor(4)as pool:rows=list(pool.map(solve,TAGS))
 write(R/'metrics'/('own.json' if '--native' in sys.argv else 'accounts.json'),rows)
