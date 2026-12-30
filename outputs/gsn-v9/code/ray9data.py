from pathlib import Path
import numpy as np,zlib,json,sys,collections,io
D=Path(__file__).resolve().parents[2]/'gsn-joint/web/data6'
T=Path('/dev/shm/gsn9/ray')
ROOT=Path(__file__).resolve().parents[1]
SCENES=['scan97','room','horse','garden','truck','lounge','scan24','bonsai']
TEACHERS=['sam1','sam2','dinov3','radio']
def unpack(sc):
 meta=json.loads((D/(sc+'.json')).read_text())
 buf=zlib.decompress(b''.join((D/n).read_bytes()for n in meta['parts']))
 out={}
 for k,(pos,t,n,tr) in meta['map'].items():
  dt=np.dtype(t);size=dt.itemsize
  x=np.frombuffer(buf,'u1',n*size,pos)
  if tr:x=x.reshape(size,n).T.copy()
  out[k]=x.view(dt).reshape(n)
 return out
def order(d):
 p=d['xyz'].reshape(-1,3)
 L,U=np.percentile(p,[.2,99.8],0)
 r=(np.clip((p-L)/(U-L),0.,1.)*(2**20-1)).astype('uint64')
 k=np.zeros(len(r),'uint64')
 for i in range(20):
  for j in range(3):k|=((r[:,j]>>i)&1)<<(3*i+j)
 return np.argsort(k,kind='stable')
if __name__=='__main__':
 import export8
 from scipy.sparse import csr_matrix
 for sc in ['scan97','garden','room']:
  d=unpack(sc)
  n=len(d['window'])
  a=order(d);b=np.argsort(a)
  mat={}
  for k in ['local','relay']:
   deg=d[k+'Degree'];print(k,n,deg.mean(),deg.max())
   z=d[k+'Weight'];to=d[k+'To']
   own=np.repeat(np.arange(n),deg)
   mat[k]=csr_matrix((z,(own,to)),shape=(n,n),dtype=float)
   print('dists',np.percentile(np.abs(b[own]-b[to]),[10,25,50,75,90,99]),'full',np.mean(z==4095),'weight',np.percentile(z,[0,5,25,50,75,95,100]),'uniq',len(np.unique(z)))
   if k=='relay':print('overlap',mat[k].multiply(mat['local']).nnz/mat['local'].nnz,'match',(mat[k]-mat['local']).nnz/mat[k].nnz)
   print('sym',mat[k].multiply(mat[k].T).nnz/mat[k].nnz)
  print('xyz loaded',d['xyz'].reshape(-1,3)[:3])
  for t in TEACHERS:
   h,x=export8.restore(sc,t)
   f=np.ascontiguousarray(x[:,61:93])
   print('teacher',t,'unique',len(np.unique(f.view('V128').ravel())),np.percentile(np.linalg.norm(f[a[1:]]-f[a[:-1]],axis=1),[10,25,50,75,90]),'geo',np.percentile(np.abs(x[:,:3]-d['xyz'].reshape(-1,3)),[50,90]))
