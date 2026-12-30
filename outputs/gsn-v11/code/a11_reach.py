"""Verified upper bounds on recall and instance IoU via the entire reachable set, relaxing SH amplitude and timing.
The 12-neighbour graph and web field are recovered from the published bytes. No evaluation labels enter BFS.
"""
from a11_causal import *
from table6 import read,write,group
import ctypes as ct, subprocess, scipy.sparse as sp, p11prep as packs
from scipy.sparse.csgraph import connected_components
work=TMP/'reach';work.mkdir(exist_ok=True)
def decoder():
 lib=work/'reach.so'
 subprocess.run(['g++','-O3','-fPIC','-ffp-contract=off','-shared',str(root/'code/a11_bfs.cc'),'-o',str(lib)],check=True)
 lib=ct.CDLL(str(lib))
 cf=ct.c_int;cd=ct.c_double
 def ptr(s):return np.ctypeslib.ndpointer(dtype=s,flags='C_CONTIGUOUS')
 pi,pf,pb=map(ptr,['int32','float32','uint8'])
 lib.edge=getattr(lib,'pass')
 lib.edge.argtypes=(pf,cf,pi,cd,pb);lib.edge.restype=None
 lib.reachable.argtypes=(cf,cf,pi,pi,pf,cd,pi)
 lib.reachable.restype=cf
 return lib
def field(sc):
 ref=next(r for r in read(dest/'p11_W11twice_proof.csv')if r['sc']==sc and r['teacher']=='sam1')
 prev=packs.data,packs.M
 try:
  packs.data=root/'ray/data10'
  packs.M=json.loads((packs.data/'manifest.json').read_text())
  adj=packs.adj(sc)
  order,=packs.unpack(sc+'-gs',['order'])
  books,codes=packs.unpack(sc+'-sam1',['books','codes'])
 finally:packs.data,packs.M=prev
 f=np.zeros((len(adj),32),'f4')
 for e,ids in zip(books.view('<f2').astype('f4').reshape(17,256,32),codes.reshape(17,-1)):f+=e[ids]
 l=np.zeros(len(f),'f8')
 for c in f.T:l+=c.astype('f8')**2
 f*=np.divide(1.,np.sqrt(l),out=np.zeros_like(l),where=l>0)[:,None]
 f[order]=f.copy()
 assert sha(f)==ref['sha'] and sha(adj)==ref['adjSha']
 return f,adj,ref
def cases(sc,lib):
 f,adj,ref=field(sc)
 n=len(adj)
 T,L=map(float,[ref['threshold'],ref['low']])
 assert 0<L<=T and np.amin(adj)>=0 and np.amax(adj)<n
 j=np.ascontiguousarray(adj.ravel())
 row=np.arange(n+1,dtype='i4')*12
 valid=np.empty(len(j),'u1')
 lib.edge(f,n,j,T,valid)
 def sparse(w):
  x=sp.csr_matrix((w,j,row),shape=(n,n),copy=True)
  x.eliminate_zeros()
  return x
 A=sparse(np.ones(len(j),'u1'));B=sparse(valid)
 X=A.maximum(A.T);Y=B.maximum(B.T)
 scnum,scc=connected_components(A,directed=True,connection='strong')
 wcnum,wcc=connected_components(A,directed=True,connection='weak')
 sn=np.bincount(scc);wn=np.bincount(wcc)
 with np.load(v.ROOT/f'ids/{sc}_sam1_Z.npz')as data:seeds=data['seeds']
 tag2graph=dict(directed=(A,-1),symmetric=(X,-1),edge=(B,-1),bothEdge=(Y,-1),seed=(B,L),bothSeed=(Y,L))
 pred={k:[]for k in tag2graph}
 buf=np.empty(n,'i4');mark=np.zeros(n,bool)
 pulse={}
 for label,subset in [('W11twice','seed'),('W11symmetric','bothSeed')]:
  proof=next(r for r in read(dest/f'p11_{label}_proof.csv') if r['sc']==sc and r['teacher']=='sam1')
  assert all(proof[k]==ref[k]for k in ['sha','adjSha','threshold','low'])
  with np.load(dest/f'p11_ids/{sc}_sam1_{label}.npz')as z:
   assert np.array_equal(seeds,z['seeds'])and sha(z['ids'])==proof['result']
   pulse[subset]=np.split(z['ids'],z['offsets'][1:-1])
 cache={}
 for i,h in enumerate(seeds):
  h=int(h)
  for tag,(gx,u)in tag2graph.items():
   if h<0:
    pred[tag].append(buf[:0].copy());continue
   p=tag,h if u>=0 or gx is B or gx is Y else scc[h] if gx is A else wcc[h]
   if p not in cache:
    end=lib.reachable(h,n,gx.indptr,gx.indices,f,u,buf)
    cache[p]=buf[:end].copy()
   pred[tag].append(cache[p])
  if h<0:continue
  assert len(pred['symmetric'][-1])==wn[wcc[h]] and len(pred['directed'][-1])>=sn[scc[h]]
  for t,subs in [('symmetric',['directed','bothEdge']),('directed',['edge']),('bothEdge',['edge','bothSeed']),('edge',['seed']),('bothSeed',['seed'])]:
   mark[pred[t][-1]]=True
   assert all(mark[pred[b][-1]].all()for b in subs)
   mark[pred[t][-1]]=False
  for subset,points in pulse.items():
   mark[pred[subset][-1]]=True
   assert mark[points[i]].all()
   mark[pred[subset][-1]]=False
 meta=dict(scene=sc,n=n,edges=A.nnz,bi_edges=X.nnz,threshold=T,lower=L,pass_edges=B.nnz,pass_bi_edges=Y.nnz,strong=scnum,weak=wcnum,
      max_strong=sn.max(),max_weak=wn.max(),checked_ids=len(seeds),checked_symmetric_ids=len(seeds),field=ref['sha'],adj=ref['adjSha'],seeds=sha(seeds))
 print('reach',sc,scnum,wcnum,'initial',seeds[0],{k:len(t[0])for k,t in pred.items()},flush=True)
 return pred,seeds,sn[scc[seeds]],meta
def measure_bounds(sc,S,c):
 pred,seeds,strong,meta=c
 with tempfile.TemporaryDirectory()as td:
  qs=ev.tasks(sc);p=Path(td);m=ev._prepare(sc,p,qs)
  R=S.Renderer(p);assert len(R.rgb)==m['n']==meta['n']
  labels=list(S.ground_truth(S.RUN/'scenes'/sc,R))
  a,m=native(sc)
  R.m._opacity.copy_(torch.from_numpy(a[:,54:55].copy()))
  g.install(R.m,dict(xyz=a[:,:3].copy(),scale=a[:,55:57].copy(),quat=a[:,57:61].copy(),dc=a[:,6:9].copy().reshape(-1,1,3)))
  check=json.loads((v.W/f'proof/{sc}_safe_sam1_alpha.json').read_text())
  assert check['geometry']==m['geometry_sha']
  scores,_=G.project(R,labels,qs,pred,{int(i):h for i,h in check['views'].items()})
  actual={audit.key(r):r for r in read(dest/'p11_W11twice_views.csv') if r['teacher']=='sam1'and r['scene']==sc}
  out=[]
  for (tag,i,view),z in scores.items():
   if tag!='directed':continue
   q=qs[i];r=actual[audit.key(dict(q,view=view))]
   assert int(r['picked'])==seeds[i] and int(r['gt_px'])==z['gt_px']
   rec=dict(scene=sc,direction=q['direction'],idx=q['idx'],click=q['click'],src=q['src'],x=q['x'],y=q['y'],view=view,picked=seeds[i],strong=strong[i]if seeds[i]>=0 else 0)
   rec.update({k:r[k]for k in ('name','size','source','n','gt_px','iou','recall','coverage','fp','fn')})
   for tag,x in pred.items():
    y=scores[tag,i,view]
    rec[tag+'_n']=len(x[i]);rec[tag+'_ceiling']=y['recall']
   assert float(r['recall'])<=rec['seed_ceiling']<=rec['edge_ceiling']<=rec['directed_ceiling']<=rec['symmetric_ceiling']
   assert rec['seed_ceiling']<=rec['bothSeed_ceiling']<=rec['bothEdge_ceiling']<=rec['symmetric_ceiling']
   out.append(rec)
  print('projected',sc,len(out),flush=True)
  return out
def summary(rows):
 from collections import defaultdict
 groups=defaultdict(list)
 for r in rows:
  for k in list(group(dict(r,env='NA')))+['all_projections']:groups[k].append(r)
  if r['source']=='True':groups['all_clicks'].append(r)
 cp=['iou','recall','coverage']+[k for k in rows[0]if k.endswith('_ceiling')]
 result=[]
 for name,grouped in groups.items():
  if name=='NA':continue
  d=dict(group=name,n=len(grouped))
  for k in cp:
   z=np.array([float(r[k])for r in grouped]);d[k]=z.mean()
   if k.endswith('_ceiling'):d[k+'_under_half']=int((z<.5).sum())
  result.append(d)
 return result
def run(scenes):
 S=ev._runtime();lib=decoder()
 torch.cuda.set_per_process_memory_fraction(1900*2**20/torch.cuda.get_device_properties(0).total_memory)
 records=[];meta=[]
 with torch.no_grad():
  for sc in scenes or ['bonsai']+[s for s in v.SC if s!='bonsai']:
   c=cases(sc,lib)
   records+=measure_bounds(sc,S,c);meta.append(c[-1])
   del c;gc.collect();torch.cuda.empty_cache()
   write(work/'reach.csv',records);write(work/'meta.csv',meta)
 if not scenes:
  assert len(records)==761
  write(dest/'a11_reach.csv',records);write(dest/'a11_reach_meta.csv',meta)
  write(dest/'a11_reach_summary.csv',summary(read(dest/'a11_reach.csv')))
 print('allocated / reserved MiB',torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':run(sys.argv[1:])
