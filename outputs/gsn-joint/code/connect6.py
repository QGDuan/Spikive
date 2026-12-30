"""A topology-only check on each current V6 scene. Never fit to evaluation labels."""
from predict6 import *
from table6 import write,summary
from relay6 import add_shared
from time import perf_counter
def run():
 folder=TMP/'connect';folder.mkdir(exist_ok=True)
 info=[]
 for sc in SCENES:
  d=Decoder(sc);q=eval6.tasks(sc);seeds=[v['seed'] for v in q];packed={}
  for tag,g in [('rbf_local',d.p.graph),('local_links',None),('relay_links',None)]:
   if g is None:g=add_shared(d.p.graph if tag=='local_links' else d.p.remote,d.f)
   d.lib.close6(d.ptr);d.ptr=None
   d.link=g
   d.ptr=d.lib.open6(g.ctypes.data,d.p.buf,d.p.model.ctypes.data,d.surface.ctypes.data,d.f.f.ctypes.data,d.threads)
   start=perf_counter()
   v=d.clicks(seeds,'observed')
   elapsed=perf_counter()-start
   packed[tag+'__ids']=np.concatenate(v);packed[tag+'__offsets']=np.r_[0,np.cumsum(list(map(len,v)))]
   print(sc,tag,int(g[1]),elapsed,flush=True)
   info.extend([dict(**r,method=tag,edges=int(g[1]),n=len(a),sha256=digest(a)) for a,r in zip(v,q)])
  np.savez(folder/(sc+'.npz'),**packed)
 write(HERE/'metrics/connect_ids6.csv',info)
if __name__=='__main__':
 if 'report' in sys.argv:write(HERE/'metrics/connect6.csv',summary(HERE/'experiment/connect'))
 else:run()
