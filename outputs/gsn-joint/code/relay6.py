"""Probe the loss of connectivity in a local Morton graph under the same frozen gate.
A cyclic ordering links co-observed samples. No test pixels enter the graph."""
from table6 import *
import bridge6 as t
def add_shared(g,f):
 from scipy.sparse import csr_matrix
 n=f.n;rng=np.random.default_rng(19437)
 src=[];dst=[]
 for i in range(f.k):
  y=f.winner[i]
  ids=np.flatnonzero((f.c[i]>0)&(y>0)&(f.quality[f.offset[i]+y]>0)).astype('i4')
  if not len(ids):continue
  rng.shuffle(ids)
  a=ids[np.argsort(y[ids],kind='stable')]
  ends=np.r_[np.flatnonzero(np.diff(y[a])),len(a)-1]
  b=np.roll(a,-1);b[ends]=a[np.r_[0,ends[:-1]+1]]
  assert (y[a]==y[b]).all()
  keep=a!=b;src.append(a[keep]);dst.append(b[keep])
 s=np.concatenate(src);d=np.concatenate(dst)
 # One undirected cycle per visible label. Duplicate neurons never add extra current.
 links=csr_matrix((np.ones(len(s),'i4'),(s,d)),shape=(n,n))
 links=links.maximum(links.T);links.data[:]=4095
 shift=3+n;local=csr_matrix(((g[shift:]&4095).astype('i4'),(g[shift:]>>12).astype('i4'),g[2:shift].astype('i4')),shape=(n,n))
 adj=links.maximum(local)
 edges=(adj.indices.astype('u4')<<12)|adj.data.astype('u4')
 return np.concatenate([np.array([n,len(edges)],'u4'),adj.indptr.astype('u4'),edges])
def report(folder,arms,output):
 count=0
 for sc in t.SCENES:
  a,b=[read(folder/f'{sc}_{arm}.csv')for arm in arms]
  ma,mb=[json.loads((folder/f'{sc}_{arm}.json').read_text())for arm in arms]
  for k in ['views','model','nclicks']:assert ma[k]==mb[k]
  for col in ('src','x','y','idx','view','click','gt_px','direction'):assert [r[col]for r in a]==[r[col]for r in b]
  for arm,data,meta in zip(arms,(a,b),(ma,mb)):
   local=ROOT/'experiment'/('bridge' if arm in ('raw','input')else 'forks')
   previous=read(local/f'{sc}_{arm}.csv')
   ref=json.loads((local/f'{sc}_{arm}.json').read_text())
   for key in ('graph','feature','model','surface','windows','edges'):assert ref[key]==meta[key],(key,sc,arm)
   assert meta['relay_edges']>meta['edges']
   assert [q['seed']for q in previous]==[q['seed']for q in data]
  count+=len(a)
 assert count==761
 write(ROOT/f'metrics/{output}.csv',summary(folder))
if __name__=='__main__':
 k=sys.argv[1];assert k in ('cold','paired')
 t.DEST=ROOT/'experiment'/('relay_'+k)
 if len(sys.argv)==2:
  report(t.DEST,('raw','input') if k=='cold' else ('reset','preserved'),'relay_'+k+'6')
 else:t.measure(*sys.argv[2:],relay=True)
