"""Paired input-to-GSN transfer. Reproject, refit local online contacts and repick.
Use the receiver fitted without this environment; do not load any V5 IDs.
This branch tests the original, training-time graph, never reuses a warm edge.
"""
from joint6 import *
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import struct,csv,time
from table6 import write,read,summary
import eval6
DEST=HERE/'experiment/bridge'
def measure(sc,arm,relay=False,picker=None):
 import observations as ob, teacher6_surface as su
 from teacher6 import Teacher6
 from input5_geometry import workspace
 from scalebatch import ScaleRelative
 from dtu_scene import inputs
 from perf5 import save
 import torch,online
 from train_extended import RUN
 from PIL import Image
 S=eval6._runtime()
 from eval_extended import all_masks
 t=Teacher6(sc)
 c=dict(t.cfg,workspace=workspace(sc),project=RUN/'corrected',model=str(TMP/f'inputs/{sc}_{arm}.ply'))
 meta=json.loads((HERE/'input'/(sc+'.json')).read_text())
 train=[v for v in t.views if v in set(map(int,meta['train']))]
 assert len(train)>1 and not set(train).intersection(t.meta['eval_views']+list(map(int,meta['held'])))
 rows=[{k:v for k,v in x.items()if k!='seed'}for x in eval6.tasks(sc)]
 sources=sorted(set(r['src']for r in rows))
 assert not set(sources)&set(train)
 modelkey='room_lounge' if sc in ('room','lounge')else sc
 model=HERE/f'models/loo/{modelkey}'
 assert sc not in {d['scene']for d in json.loads((model/'training6.json').read_text())}
 with tempfile.TemporaryDirectory(dir=TMP)as td,torch.no_grad():
  path=Path(td);(path/'config.json').write_text(json.dumps(c,default=str))
  (path/'obs').mkdir()
  scene,f,views=inputs(c);xyz,axes,op=scene;n=len(xyz)
  assert 0<n<2**20
  np.savez(path/'obs/scene.npz',f=f)
  raw=Path(c['model']).read_bytes();ply=np.frombuffer(raw,dtype='<f4',offset=raw.index(b'end_header\n')+11).reshape(n,110)
  assert np.array_equal(ply[:,61:93],f)
  print(sc,arm,n,train,flush=True)
  fun=su.build(path);ray=ob.build(path)
  cams={int(Path(a[0]).stem):a for a in views}
  def frame(v):
   if v not in train:return None
   name,w,h,K,R,T=cams[v]
   ids,wt,r=ob.render(ray,scene,cams[v],2,True)
   r=r[r['w']>.0005]
   peak=np.zeros(n,'f4');np.maximum.at(peak,r['id'],r['w'])
   use=peak[r['id']]==r['w'];pix=np.zeros(n,'i4')
   pix[r['id'][use]]=r['pix'][use]
   y,x=np.divmod(pix,ids.shape[1])
   del r,ids
   with Image.open(c['workspace']/'images_undistorted'/name)as im:
    img=np.ascontiguousarray(np.asarray(im.convert('RGB'))[1::2,1::2,:])
   pos=xyz@R.T+T;mat=np.ascontiguousarray(np.column_stack([pos,axes[:,:,0]@R.T,axes[:,:,1]@R.T,op]),dtype='f8')
   order=np.argsort(pos[:,2],kind='stable').astype('i4')
   centre=np.ascontiguousarray(-T@R,dtype='f8')
   sums,mx,quality=np.zeros((3,n),'f4');st=np.zeros(4,'f8');p=su.ptr
   count=fun(p(mat),p(order),n,w,h,2,K[0],K[1],K[2]-.5,K[3]-.5,p(ply),p(centre),p(img),p(sums),p(mx),p(quality),p(st))
   assert count>=0 and st[2]<=1.000001 and np.isclose(sums.sum(dtype='f8'),st[0],rtol=1.e-6)
   u=np.sqrt((-np.expm1(-sums))*mx.clip(0,1))*quality.clip(0,1)
   return np.column_stack((2*x+1,2*y+1)),np.clip(peak/.1,0,1),np.rint(255*u).astype('u1')
  with ThreadPoolExecutor(4)as pool:obs=list(pool.map(frame,t.views))
  buff=[struct.pack('<II',n,15)];sf=np.zeros((n,15),'u1')
  for i,v in enumerate(t.views):
   if obs[i] is None:
    buff.append(struct.pack('<III',1,1,1)+bytes(4+3*n));continue
   coords,confidence,sf[:,i]=obs[i]
   with np.load(RUN/f'lab/{sc}/grid{v}.npz')as z:buff.append(online.table(z,coords,confidence))
  buf=b''.join(buff)
  g=online.contacts(torch.as_tensor(xyz,device='cuda'),torch.as_tensor(f,device='cuda'),0).view('u4')
  print('graph',g[1],flush=True)
  subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(Path(online.__file__).with_name('episode.cpp')),'-o',td+'/episode.so'],check=True)
  fn=ct.CDLL(td+'/episode.so').episodes
  fn.argtypes=[ct.c_void_p,ct.c_char_p,ct.c_void_p,ct.c_uint32,ct.c_uint32,ct.c_void_p,ct.c_void_p]
  fn.restype=None
  rng=np.random.default_rng(19437)
  seeds=rng.choice(n,min(4096,n),replace=False).astype('u4')
  hist=np.zeros((n,42),'f4');stats=np.zeros(8,'u8')
  fn(g.ctypes.data,buf,seeds.ctypes.data,len(seeds),8192,hist.ctypes.data,stats.ctypes.data)
  assert hist.sum(dtype='f8')==stats[5]+stats[6]
  policy=online.learn_loss(torch.as_tensor(hist,device='cuda')).T.contiguous().cpu().numpy()
  p=SimpleNamespace(graph=g,remote=g,n=n,buf=buf,model=policy)
  z=Decoder.__new__(Decoder);z.sc=sc;z.lib=native();z.n=n;z.lock=threading.Lock()
  z.threads=4;z.surface=sf;z.p=p;z.f=ScaleRelative(sc,p,path,policy);_=z.f.views
  if relay:
   from relay6 import add_shared
   p.remote=add_shared(g,z.f)
  z.ptr=z.lib.open6(p.remote.ctypes.data,buf,policy.ctypes.data,sf.ctypes.data,z.f.f.ctypes.data,z.threads)
  z.out=np.empty((z.threads,n),np.int32);z.counts=np.empty((z.threads,n+1,2),np.uint32)
  z.params={'joint':np.fromfile(model/'joint.bin','<f4')}
  for src in sources:
   if picker:
    picker(z,ob,ray,scene,cams[src],[q for q in rows if q['src']==src])
   else:
    rays=ob.render(ray,scene,cams[src],1,False)[0]
    for q in rows:
     if q['src']==src:q['seed']=int(rays[q['y'],q['x']])
  pred=z.clicks([q['seed']for q in rows],'observed')
  for arr,row in zip(pred,rows):
   assert (len(arr)==0 and row['seed']==-1)or(arr[0]==row['seed'] and len(arr)==len(np.unique(arr)))
  print(sc,arm,len(rows),'predictions',flush=True)
  renderer=S.Renderer(path)
  assert np.array_equal(renderer.m._semantic.cpu().numpy(),f)
  labels=list(S.ground_truth(RUN/'scenes'/sc,renderer))
  results=[]
  for q,arr in zip(rows,pred):
   name,size,env,gt_views=labels[q['idx']]
   for v,(gt,neg) in gt_views.items():
    A,pix=all_masks(renderer,v,{arm:(arr,)})
    assert np.isfinite(pix[arm]).all()
    mask=pix[arm]>=.5
    results.append(dict(q,method=arm,name=name,size=size,env=env,view=v,source=v==q['src'],n=len(arr),sha256=digest(arr),**S.score(mask,gt),coverage=float((A[gt]>=.5).mean()),gt_px=int(gt.sum()),bleed=int((mask&neg).sum())if neg is not None else ''))
  assert len(results)==len(eval6.read_csv(OUT/f'metrics/relief5_{sc}.csv'))
  info=dict(scene=sc,method=arm,n=n,views=train,edges=int(g[1]),relay_edges=int(p.remote[1]),feature=digest(f),graph=digest(g),surface=digest(sf),model=digest(z.params['joint']),windows=np.bincount(policy[0],minlength=4).tolist(),supported=int((hist.sum(1)>0).sum()),nclicks=len(rows),nmiss=sum(q['seed']==-1 for q in rows))
  DEST.mkdir(exist_ok=True,parents=True)
  (DEST/f'{sc}_{arm}.json').write_text(json.dumps(info,indent=1))
  write(DEST/f'{sc}_{arm}.csv',results)
  print(info,flush=True)
def report():
 count=0
 for sc in SCENES:
  a,b=[read(DEST/f'{sc}_{arm}.csv') for arm in ('raw','input')]
  ma,mb=[json.loads((DEST/f'{sc}_{arm}.json').read_text()) for arm in ('raw','input')]
  assert ma['views']==mb['views'] and ma['model']==mb['model']
  for k in ['src','x','y','idx','view','click','gt_px','direction']:
   assert [q[k]for q in a]==[q[k]for q in b]
  count+=len(a)
 assert count==761
 write(HERE/'metrics/bridge6.csv',summary(DEST))
if __name__=='__main__':
 if sys.argv[1]=='report':report()
 else:measure(*sys.argv[1:])
